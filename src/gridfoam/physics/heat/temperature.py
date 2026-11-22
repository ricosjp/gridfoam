"""Boussinesq temperature equation and the turbulent thermal diffusivity.

``ddt(T) + div(phi, T) - laplacian(nu/Pr + nut/Prt, T)``, following
OpenFOAM 2412 ``buoyantBoussinesqSimpleFoam`` and
``buoyantBoussinesqPimpleFoam``, with the ``ddt`` term omitted for
steady SIMPLE. ``fvOptions`` and MRF are not included. Optional
single-region P1 radiation adds ``ST`` through
:mod:`gridfoam.physics.heat.radiation`. Buoyancy is in
:mod:`gridfoam.physics.heat.buoyancy`.
"""

from __future__ import annotations

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.boundary.conditions.interfaces import BoundaryInputs
from gridfoam.boundary.correct import (
    correct_coupled_boundary,
)
from gridfoam.core.fields import CellField, FaceField, require_boundary
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.equation.interfaces import EquationResult, IEquation
from gridfoam.equation.solve import solve_equation, weighted_matrix
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.interfaces import ISolverProvider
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
    NU,
    TEMPERATURE,
    VISCOSITY,
)
from gridfoam.meta.term_names import (
    OperatorWeights,
    TermName,
    ddt_name,
    div_name,
    laplacian_name,
    source_name,
)
from gridfoam.physics.heat._fields import corrected_scalar
from gridfoam.physics.heat.radiation import (
    RadiationState,
    temperature_radiation_matrix,
)
from gridfoam.utils.dimensions import (
    PhlowerDimensionTensor,
    assert_compatible,
    dimTemperature,
    dimThermalDiffusivity,
    dimViscosity,
    dimVolumetricFlux,
)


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
    return correct_coupled_boundary(
        alphat,
        BoundaryInputs(
            phi=phi,
            nu=as_cell_viscosity(molecular, alphat.grid),
            k=k,
            pr=pr,
            prt=prt,
        ),
    )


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
        operators: OperatorWeights | None = None,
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
        return correct_coupled_boundary(
            field,
            BoundaryInputs(
                phi=phi,
                nu=nu,
                pr=pr,
                nut=eddy,
                alphat=alphat,
                prt=prt,
                rho_cp_ref=rho_cp,
                qr=None if radiation is None else radiation.qr,
            ),
        )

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
        # A wall nut may be negative to match the momentum wall shear;
        # it carries no heat, so the wall diffusivity stays molecular.
        turb_b = nut_b.map(lambda block: torch.clamp(block, min=0.0) / prt)
    data = nu / pr + turb
    psi = nu_b.map(lambda block: block / pr) + turb_b
    return CellField.zeros(
        grid, dimension=dimThermalDiffusivity, name=ALPHA_EFF
    ).as_calculated(data, psi, dimThermalDiffusivity)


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
    field = corrected_scalar(value, VISCOSITY)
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
