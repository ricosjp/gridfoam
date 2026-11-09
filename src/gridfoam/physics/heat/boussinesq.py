"""Boussinesq buoyancy and the temperature equation.

The expressions follow OpenFOAM 2412 ``buoyantBoussinesqSimpleFoam`` and
``buoyantBoussinesqPimpleFoam``.  ``rhok = 1 - beta*(T - TRef)``.
``gh = (g & C) - ghRef`` and ``ghf = (g & Cf) - ghRef``, with

``ghRef = (g & (cmptMag(g)/|g|))*hRef``

when ``|g| > SMALL`` and zero otherwise (``gh.H``).  The momentum body
force is ``fvc::reconstruct((-ghf*snGrad(rhok))*magSf)``.  The pressure
flux is ``phig = -rAUf*ghf*snGrad(rhok)*magSf``.  Absolute pressure is
``p = p_rgh + rhok*gh``.  The temperature equation is

``ddt(T) + div(phi, T) - laplacian(nu/Pr + nut/Prt, T)``

with the ``ddt`` term omitted for steady SIMPLE, which has none.
``fvOptions`` and MRF are not included. Optional single-region P1
radiation adds ``ST`` through :mod:`gridfoam.physics.heat.radiation`.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.boundary.conditions.flow import InletOutletBC
from gridfoam.boundary.conditions.heat import ExternalWallHeatFluxTemperatureBC
from gridfoam.boundary.conditions.wall import AlphatWallFunctionBC
from gridfoam.boundary.correct import (
    correct_boundary,
    evaluate_local_boundaries,
)
from gridfoam.core.fields import CellField, FaceField, require_boundary
from gridfoam.core.grid.interface import IGrid
from gridfoam.equation.helper import solve_equation, weighted_matrix
from gridfoam.equation.interfaces import EquationResult, IEquation
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.fv.operators.reconstruct import reconstruct
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.linalg.performance import SolverPerformance
from gridfoam.meta.config.property import BoussinesqConfig
from gridfoam.meta.enums import (
    BoundaryKind,
    EquationName,
    FaceSide,
    SolverGradMode,
)
from gridfoam.meta.field_names import (
    ALPHA_EFF,
    ALPHA_T,
    GH,
    GHF,
    NU,
    PRESSURE,
    RHOK,
    TEMPERATURE,
    VISCOSITY,
    FieldName,
)
from gridfoam.meta.term_names import (
    TermName,
    ddt_name,
    div_name,
    laplacian_name,
    source_name,
)
from gridfoam.physics.heat.radiation import (
    RadiationState,
    temperature_radiation_matrix,
)
from gridfoam.utils.dimensions import (
    PhlowerDimensionTensor,
    assert_compatible,
    dimless,
    dimSpecificEnergy,
    dimTemperature,
    dimThermalDiffusivity,
    dimViscosity,
    dimVolumetricFlux,
)
from gridfoam.utils.safe import small_like


# ---------------------------------------------------------------------------
# Buoyancy
# ---------------------------------------------------------------------------
def density_ratio(temperature: CellField, heat: BoussinesqConfig) -> CellField:
    """Boussinesq density ratio ``rhok = 1 - beta*(T - TRef)``.

    Evaluated on cells and boundary faces so ``snGrad(rhok)`` follows
    ``-beta*snGrad(T)``.

    Parameters
    ----------
    temperature : CellField
        Temperature ``T``.  Its boundary is corrected when it has not
        been evaluated yet.
    heat : BoussinesqConfig
        ``beta`` and ``TRef``.

    Returns
    -------
    CellField
        Dimensionless ``rhok`` with a calculated boundary, so
        ``snGrad(rhok)`` is ``-beta*snGrad(T)``.
    """
    assert_compatible(temperature.dimension, dimTemperature, TEMPERATURE)
    field = _corrected_scalar(temperature, TEMPERATURE)
    beta = field.data.new_full((), heat.beta)
    reference = field.data.new_full((), heat.t_ref)
    data = 1.0 - beta * (field.data - reference)
    psi = (
        require_boundary(field)
        .psi.map(lambda block: 1.0 - beta * (block - reference))
        .with_dimension(dimless)
    )
    return CellField.zeros(
        field.grid, name=RHOK, dimension=dimless
    ).as_calculated(data, psi, dimless)


def absolute_pressure(
    pressure: CellField,
    temperature: CellField,
    heat: BoussinesqConfig,
) -> CellField:
    """Absolute kinematic pressure from ``p_rgh`` and buoyancy.

    Reconstructs ``p = p_rgh + rhok*gh`` on cells and faces.

    Parameters
    ----------
    pressure : CellField
        Solved kinematic pressure ``p_rgh``.
    temperature : CellField
        Temperature used for ``rhok``.
    heat : BoussinesqConfig
        Gravity, ``hRef``, ``beta`` and ``TRef``.

    Returns
    -------
    CellField
        Absolute kinematic pressure.  The cell dimension of ``pressure``
        is kept.  Face values use ``ghf``.
    """
    ratio = density_ratio(temperature, heat)
    potential = _gh_field(pressure.grid, heat)
    summed = pressure + ratio * potential
    return summed.with_name(PRESSURE)


def hydrostatic_flux(
    temperature: CellField,
    heat: BoussinesqConfig,
    scheme: IDiscretization,
) -> FaceField:
    """Hydrostatic buoyancy flux through each face.

    Forms ``-ghf * snGrad(rhok) * |Sf|``, the face contribution that
    enters the pressure / flux corrector.

    Parameters
    ----------
    temperature : CellField
        Temperature entering the momentum or pressure equation.
    heat : BoussinesqConfig
        Gravity and ``hRef``.
    scheme : IDiscretization
        ``snGrad(rhok)`` is read from ``snGradSchemes``.

    Returns
    -------
    FaceField
        Scalar flux.  Positive along ``Sf`` on internal faces and out of
        the adjacent cell on boundary faces, with dimension ``[L^3/T^2]``.
        Multiplication by ``rAUf`` gives a volumetric flux.
    """
    ratio = density_ratio(temperature, heat)
    gradient = scheme.fvc.sn_grad(ratio)
    weighted = _face_gh(temperature.grid, heat) * gradient
    return (weighted * FaceField.mag_Sf(temperature.grid)).map(torch.neg)


def pressure_flux(r_auf: FaceField, hydrostatic: FaceField) -> FaceField:
    """Buoyancy correction added to the predicted face flux.

    Scales the hydrostatic flux by the interpolated reciprocal momentum
    diagonal ``rAUf``.

    Parameters
    ----------
    r_auf : FaceField
        Interpolated reciprocal momentum diagonal.
    hydrostatic : FaceField
        ``-ghf*snGrad(rhok)*magSf``.

    Returns
    -------
    FaceField
        Buoyancy contribution added to ``phiHbyA``.
    """
    return r_auf * hydrostatic


def buoyancy_source(
    temperature: CellField,
    heat: BoussinesqConfig,
    scheme: IDiscretization,
) -> Float[Tensor, "C 3"]:
    """Cell buoyancy force reconstructed from the hydrostatic face flux.

    Reconstructs ``(-ghf * snGrad(rhok) * |Sf|)`` into a cell vector
    (OpenFOAM ``fvc::reconstruct``).

    Parameters
    ----------
    temperature : CellField
        Temperature used for ``rhok``.
    heat : BoussinesqConfig
        Gravity and ``hRef``.
    scheme : IDiscretization
        Surface-normal gradient scheme for ``rhok``.

    Returns
    -------
    Tensor
        Cell vector.  The momentum equation multiplies it by the cell
        volume, as ``fvVectorMatrix == reconstruct(...)`` does.
        A bound weight scales that source outside this function.
    """
    return reconstruct(hydrostatic_flux(temperature, heat, scheme))


# ---------------------------------------------------------------------------
# Temperature equation
# ---------------------------------------------------------------------------
def refresh_alphat(
    alphat: CellField,
    phi: FaceField,
    molecular: CellField | float,
    eddy: CellField | None,
    k: CellField | None,
    heat: BoussinesqConfig,
) -> CellField:
    """Set ``alphat = nut/Prt`` and evaluate its configured wall laws.

    Parameters
    ----------
    alphat : CellField
        Turbulent thermal diffusivity whose cell values are replaced.
    phi : FaceField
        Volumetric flux used by ``inletOutlet`` boundaries.
    molecular : CellField or float
        Laminar kinematic viscosity supplied to the wall function.
    eddy : CellField or None
        Turbulent viscosity ``nut``, or ``None`` to set ``alphat`` to zero.
    k : CellField or None
        Turbulent kinetic energy required by ``alphatWallFunction``.
    heat : BoussinesqConfig
        Laminar and turbulent Prandtl numbers ``Pr`` and ``Prt``.

    Returns
    -------
    CellField
        Updated ``alphat`` after the viscosity assignment and boundary
        evaluation.

    Raises
    ------
    ValueError
        An ``alphatWallFunction`` patch is present and ``k`` is missing.
    """
    pr = alphat.data.new_full((), heat.pr)
    prt = alphat.data.new_full((), heat.prt)
    data = torch.zeros_like(alphat.data) if eddy is None else eddy.data / prt
    alphat = alphat.with_data(data)
    evaluations = evaluate_local_boundaries(alphat)
    if alphat.boundary is None:
        return correct_boundary(alphat, evaluations)
    nu = as_cell_viscosity(molecular, alphat.grid)
    for name, condition in alphat.boundary.patches.items():
        if not isinstance(condition, (AlphatWallFunctionBC, InletOutletBC)):
            continue
        for patch in alphat.grid.patches[name]:
            if not patch.num_faces:
                continue
            key = (name, patch.kind, patch.side)
            if isinstance(condition, AlphatWallFunctionBC):
                if k is None:
                    raise ValueError("alphatWallFunction requires k")
                evaluations[key] = condition.evaluate(
                    alphat, patch, nu=nu, k=k, pr=pr, prt=prt
                )
            else:
                evaluations[key] = condition.evaluate(alphat, patch, phi=phi)
    return correct_boundary(alphat, evaluations)


class TemperatureEquation(IEquation):
    """ddt(T) + div(phi,T) - laplacian(alphaEff,T) = radiation."""

    def __init__(
        self,
        scheme: IDiscretization,
        phi: FaceField,
        molecular: CellField | float,
        eddy: CellField | None,
        heat: BoussinesqConfig,
        *,
        operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
        alphat: CellField | None = None,
        radiation: RadiationState | None = None,
    ) -> None:
        self.scheme, self.phi = scheme, phi
        self.molecular, self.eddy, self.heat = molecular, eddy, heat
        self.operators = {} if operators is None else operators
        self.alphat, self.radiation = alphat, radiation
        self.nu = as_cell_viscosity(molecular, phi.grid)
        self.pr = self.nu.data.new_full((), heat.pr)
        self.prt = self.nu.data.new_full((), heat.prt)
        self.rho_cp = self.nu.data.new_full((), heat.rho_cp_ref)

    @property
    def name(self) -> EquationName:
        """Equation identity used to select temperature operator weights."""
        return EquationName.TEMPERATURE

    def correct(self, field: CellField) -> CellField:
        nu, pr, prt, rho_cp = self.nu, self.pr, self.prt, self.rho_cp
        eddy, alphat, radiation, phi = (
            self.eddy,
            self.alphat,
            self.radiation,
            self.phi,
        )
        evaluations = evaluate_local_boundaries(field)
        if field.boundary is not None and not field.calculated:
            for name, condition in field.boundary.patches.items():
                for patch in field.grid.patches[name]:
                    if not patch.num_faces:
                        continue
                    key = (name, patch.kind, patch.side)
                    if isinstance(condition, ExternalWallHeatFluxTemperatureBC):
                        evaluations[key] = condition.evaluate(
                            field,
                            patch,
                            nu=nu,
                            pr=pr,
                            nut=eddy,
                            alphat=alphat,
                            prt=prt,
                            rho_cp_ref=rho_cp,
                            qr=None if radiation is None else radiation.qr,
                        )
                    elif isinstance(condition, InletOutletBC):
                        evaluations[key] = condition.evaluate(
                            field, patch, phi=phi
                        )
        return correct_boundary(field, evaluations)

    def assemble(
        self,
        field: CellField,
        *,
        dt: float | None = None,
        r_delta_t: Tensor | CellField | None = None,
        memory: CrankNicolsonMemory | None = None,
    ) -> dict[TermName, FvMatrix]:
        if field.name != TEMPERATURE:
            raise ValueError("temperature requires the field name T")
        assert_compatible(field.dimension, dimTemperature, TEMPERATURE)
        assert_compatible(
            self.phi.dimension, dimVolumetricFlux, "temperature phi"
        )
        molecular, eddy, heat = self.molecular, self.eddy, self.heat
        alphat, radiation = self.alphat, self.radiation
        scheme, phi = self.scheme, self.phi
        alpha = _alpha_eff(molecular, eddy, heat, field.grid, alphat=alphat)
        # ddt(T) + div(phi,T) - laplacian(alphaEff,T) = radiation source.
        fvm = scheme.fvm
        terms = {
            ddt_name(TEMPERATURE): fvm.ddt(
                field, dt, r_delta_t=r_delta_t, memory=memory
            ),
            div_name(TEMPERATURE): fvm.div(phi, field),
            laplacian_name(TEMPERATURE, ALPHA_EFF): -fvm.laplacian(
                alpha, field
            ),
            source_name(TEMPERATURE): temperature_radiation_matrix(
                field, radiation, heat
            ),
        }
        return terms

    def matrix(
        self,
        field: CellField,
        *,
        dt: float | None = None,
        r_delta_t: Tensor | CellField | None = None,
        memory: CrankNicolsonMemory | None = None,
    ) -> FvMatrix:
        """Assemble a boundary-corrected field and apply term weights.

        Parameters
        ----------
        field : CellField
            Temperature corrected at the boundary before assembly.
        dt : float, optional
            Time-step width passed to ``ddt``, or ``None`` to omit it.
        r_delta_t : Tensor or CellField, optional
            Cell-wise inverse time steps for ``localEuler``.
        memory : CrankNicolsonMemory, optional
            Persistent derivative history for ``ddt``.

        Returns
        -------
        FvMatrix
            Weighted sum of the temperature terms.
        """
        return weighted_matrix(
            self,
            field,
            self.operators,
            dt=dt,
            r_delta_t=r_delta_t,
            memory=memory,
        )

    def solve(
        self,
        field: CellField,
        solution: ISolverProvider,
        *,
        dt: float | None = None,
        final: bool = False,
        r_delta_t: Tensor | CellField | None = None,
        memory: CrankNicolsonMemory | None = None,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    ) -> EquationResult:
        """Assemble, weight, relax and solve the temperature equation.

        Parameters
        ----------
        field : CellField
            Initial temperature whose boundaries are corrected before
            assembly and again on the solved field.
        solution : ISolverProvider
            Solver and relaxation settings selected by ``field.name``.
        dt : float, optional
            Time-step width passed to ``ddt``, or ``None`` to omit it.
        final : bool, optional
            Select the ``Final`` solver and relaxation entries.
        r_delta_t : Tensor or CellField, optional
            Cell-wise inverse time steps for ``localEuler``.
        memory : CrankNicolsonMemory, optional
            Persistent derivative history for ``ddt``.
        grad_mode : SolverGradMode, optional
            ``adjoint`` uses one transposed solve, and ``unrolled``
            records a Krylov iteration.

        Returns
        -------
        EquationResult
            Solved temperature, linear-solve report and unweighted term
            matrices.
        """
        return solve_equation(
            self,
            field,
            solution,
            self.operators,
            dt=dt,
            final=final,
            r_delta_t=r_delta_t,
            memory=memory,
            grad_mode=grad_mode,
        )


def solve_temperature(
    temperature: CellField,
    phi: FaceField,
    molecular: CellField | float,
    eddy: CellField | None,
    heat: BoussinesqConfig,
    scheme: IDiscretization,
    solution: ISolverProvider,
    operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
    *,
    dt: float | None,
    r_delta_t: Float[Tensor, " C"] | CellField | None,
    memory: CrankNicolsonMemory | None,
    final: bool,
    grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    alphat: CellField | None = None,
    radiation: RadiationState | None = None,
) -> tuple[CellField, SolverPerformance]:
    """Solve ``ddt(T) + div(phi, T) - laplacian(alphaEff, T) == ST``.

    ``alphaEff = nu/Pr + alphat`` with ``alphat = nut/Prt`` when no
    ``alphat`` field is supplied. Optional P1 radiation contributes
    ``ST``. Steady SIMPLE passes ``dt=None``.

    Parameters
    ----------
    temperature : CellField
        Temperature at the start of the equation.  Its name is ``T``.
    phi : FaceField
        Volumetric flux.
    molecular : CellField or float
        Laminar kinematic viscosity ``nu``.
    eddy : CellField or None
        Turbulent viscosity ``nut``.  ``None`` is laminar flow.
    heat : BoussinesqConfig
        ``Pr``, ``Prt`` and ``rhoCpRef``.
    scheme : IDiscretization
        Case ``fvSchemes``.
    solution : ISolverProvider
        Solver and relaxation for ``T``.
    operators : mapping, optional
        Weights for named temperature terms.
    dt : float or None
        Time step.  ``None`` keeps ``ddt(T)`` as a zero matrix.
    r_delta_t : Tensor or CellField or None
        Local reciprocal time step for ``localEuler``.
    memory : CrankNicolsonMemory or None
        Crank-Nicolson derivative store for ``T``.
    final : bool
        Use the ``Final`` solver and relaxation entries.
    grad_mode : SolverGradMode, optional
        ``adjoint`` differentiates with one transposed solve.
        ``unrolled`` records a Krylov iteration.
    alphat : CellField or None
        Turbulent thermal diffusivity.  ``None`` uses ``nut/Prt``.
    radiation : RadiationState or None
        Optional P1 state for the ``ST`` source.

    Returns
    -------
    temperature : CellField
        Solved temperature with a corrected boundary.
    performance : SolverPerformance
        The linear solve.
    """
    result = TemperatureEquation(
        scheme,
        phi,
        molecular,
        eddy,
        heat,
        operators=operators,
        alphat=alphat,
        radiation=radiation,
    ).solve(
        temperature,
        solution,
        dt=dt,
        final=final,
        r_delta_t=r_delta_t,
        memory=memory,
        grad_mode=grad_mode,
    )
    return result.field, result.performance


def _alpha_eff(
    molecular: CellField | float,
    eddy: CellField | None,
    heat: BoussinesqConfig,
    grid: IGrid,
    *,
    alphat: CellField | None = None,
) -> CellField:
    """Effective thermal diffusivity for the energy equation.

    Forms ``nu/Pr + alphat`` (laminar plus turbulent) with a calculated
    boundary so face values stay consistent with the cells.
    """
    nu, nu_b = _cell_and_face_viscosity(molecular, grid)
    pr = nu.new_full((), heat.pr)
    if alphat is not None:
        turb, turb_b = _cell_and_face_viscosity(alphat, grid)
    elif eddy is None:
        turb = torch.zeros_like(nu)
        turb_b = FaceField.filled(
            grid, dimThermalDiffusivity, value=0.0, name=ALPHA_T
        )
    else:
        prt = nu.new_full((), heat.prt)
        nut, nut_b = _cell_and_face_viscosity(eddy, grid)
        turb = nut / prt
        turb_b = nut_b.map(lambda block: block / prt)
    data = nu / pr + turb
    psi = nu_b.map(lambda block: block / pr) + turb_b
    return CellField.zeros(
        grid, dimension=dimThermalDiffusivity, name=ALPHA_EFF
    ).as_calculated(data, psi, dimThermalDiffusivity)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def as_cell_viscosity(molecular: CellField | float, grid: IGrid) -> CellField:
    """Molecular viscosity as a cell field for heat boundary evaluation.

    Parameters
    ----------
    molecular : CellField or float
        Laminar kinematic viscosity, as a field or a single number.
    grid : IGrid
        Mesh used to build a uniform field from a number.

    Returns
    -------
    CellField
        Cell viscosity, uniform on cells and faces when built from a
        number.
    """
    if isinstance(molecular, CellField):
        assert_compatible(
            molecular.dimension, dimViscosity, "molecular viscosity"
        )
        return molecular
    data = grid.cell_volumes.new_full((grid.num_cells,), float(molecular))
    faces = FaceField.filled(
        grid, dimViscosity, value=float(molecular), name=NU
    )
    return CellField.zeros(grid, dimension=dimViscosity, name=NU).as_calculated(
        data, faces, dimViscosity
    )


def _gh_field(grid: IGrid, heat: BoussinesqConfig) -> CellField:
    """Gravitational potential ``g·x - g·hRef`` on cells and faces."""
    return CellField.zeros(
        grid, dimension=dimSpecificEnergy, name=GH
    ).as_calculated(
        _cell_gh(grid, heat),
        _face_gh(grid, heat),
        dimSpecificEnergy,
    )


def _cell_gh(grid: IGrid, heat: BoussinesqConfig) -> Float[Tensor, " C"]:
    gravity = grid.cell_centers.new_tensor(heat.g)
    reference = _gh_reference(gravity, gravity.new_full((), heat.h_ref))
    return grid.cell_centers @ gravity - reference


def _face_gh(grid: IGrid, heat: BoussinesqConfig) -> FaceField:
    """Potential at internal faces and each side's actual boundary point."""
    gravity = grid.cell_centers.new_tensor(heat.g)
    reference = _gh_reference(gravity, gravity.new_full((), heat.h_ref))
    internal = grid.internal
    single = grid.face_centers[internal.single_idx] @ gravity - reference
    domain = (
        grid.boundary_centers(BoundaryKind.DOMAIN, FaceSide.OWNER) @ gravity
        - reference
    )
    immersed = []
    for side in (FaceSide.OWNER, FaceSide.NEIGHBOUR):
        # The two cuts can lie at different heights (e.g. a thin solid).
        # Neither generally coincides with the background face centre.
        points = grid.boundary_centers(BoundaryKind.IMMERSED, side)
        immersed.append(points @ gravity - reference)
    return FaceField(
        grid,
        single,
        domain,
        immersed[0],
        immersed[1],
        dimension=dimSpecificEnergy,
        name=GHF,
    )


def _gh_reference(
    gravity: Float[Tensor, " 3"], h_ref: Float[Tensor, ""]
) -> Float[Tensor, ""]:
    """Hydrostatic reference offset from ``hRef``.

    Projects gravity onto ``abs(g)/|g|`` and multiplies by ``hRef``.
    Returns zero when ``|g|`` is negligible.
    """
    magnitude = torch.linalg.vector_norm(gravity)
    if magnitude <= small_like(magnitude):
        return gravity.new_zeros(())
    direction = gravity.abs() / magnitude
    return torch.dot(gravity, direction) * h_ref


def _cell_and_face_viscosity(
    value: CellField | float, grid: IGrid
) -> tuple[Float[Tensor, " C"], FaceField]:
    if not isinstance(value, CellField):
        number = float(value)
        return (
            grid.cell_volumes.new_full((grid.num_cells,), number),
            FaceField.filled(grid, dimViscosity, value=number, name=VISCOSITY),
        )
    assert_compatible(value.dimension, dimViscosity, value.name or VISCOSITY)
    if value.boundary is None:
        if not value.is_scalar:
            raise ValueError("viscosity must be a scalar cell field")
        return value.data, _faces_from_cells(
            value.grid, value.data, dimension=value.dimension
        )
    field = _corrected_scalar(value, VISCOSITY)
    return field.data, require_boundary(field).psi


def _faces_from_cells(
    grid: IGrid,
    data: Float[Tensor, " C"],
    *,
    dimension: PhlowerDimensionTensor,
) -> FaceField:
    """Face viscosity of a field that has no patch conditions.

    Internal faces use the linear average.  Boundary faces take the
    adjacent cell, which is the value a ``calculated`` patch stores.

    Parameters
    ----------
    grid : IGrid
        Mesh that owns the face layout.
    data : Tensor
        Scalar cell values.
    dimension : PhlowerDimensionTensor
        Dimension stamped on the face field.

    Returns
    -------
    FaceField
        Face values of ``data``.
    """
    internal = grid.internal
    single = (
        internal.w_s * data[internal.owner_s]
        + (1.0 - internal.w_s) * data[internal.neighbour_s]
    )
    domain = data[grid.boundary_cells(BoundaryKind.DOMAIN, FaceSide.OWNER)]
    upper = data[grid.boundary_cells(BoundaryKind.IMMERSED, FaceSide.OWNER)]
    lower = data[grid.boundary_cells(BoundaryKind.IMMERSED, FaceSide.NEIGHBOUR)]
    return FaceField(
        grid,
        single,
        domain,
        upper,
        lower,
        dimension=dimension,
        name=VISCOSITY,
    )


def _corrected_scalar(field: CellField, label: FieldName) -> CellField:
    """Ensure a scalar field has an evaluated boundary."""
    if not field.is_scalar:
        raise ValueError(f"{label} must be a scalar cell field")
    boundary = field.boundary
    if boundary is not None and boundary.values is not None:
        return field
    return correct_boundary(field)
