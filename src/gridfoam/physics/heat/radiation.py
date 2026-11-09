"""Single-region P1 radiation for Boussinesq heat transfer.

Follows OpenFOAM ``radiationModels::P1``:

``laplacian(gamma, G) - Sp(a, G) = -4 e sigma T^4 - E``

with ``gamma = 1 / max(3 a + sigmaEff, SMALL)``. The temperature source is
the OpenFOAM ``ST(rhoCpRef, T)`` linearisation of ``T^4``. Coefficients
come from the radiation and heat configuration. The ``G`` equation
accepts operator weights on ``laplacian(gammaRad, G)``,
``dissipation(G)`` and ``source(G)``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.boundary.conditions.basic import ZeroGradientBC
from gridfoam.boundary.conditions.flow import InletOutletBC
from gridfoam.boundary.conditions.heat import MarshakRadiationBC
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
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.linalg.performance import SolverPerformance
from gridfoam.meta.config.property import (
    BoussinesqConfig,
    RadiationConfig,
)
from gridfoam.meta.enums import (
    EquationName,
    RadiationModelType,
    SolverGradMode,
)
from gridfoam.meta.field_names import (
    GAMMA_RAD,
    INCIDENT_RADIATION,
    QR,
    FieldName,
)
from gridfoam.meta.term_names import (
    TermName,
    dissipation_name,
    laplacian_name,
    source_name,
)
from gridfoam.utils.dimensions import (
    PhlowerDimensionTensor,
    assert_compatible,
    dimEnergyFlux,
    dimRadiationDiffusivity,
    dimTemperature,
)
from gridfoam.utils.safe import small_like


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
@dataclass
class RadiationState:
    """Cached P1 fields for one grid."""

    config: RadiationConfig
    G: CellField
    qr: FaceField
    gamma: CellField | None = None


def create_radiation_state(
    grid: IGrid,
    config: RadiationConfig | None,
    g_field: CellField | None = None,
) -> RadiationState | None:
    """Build a P1 state, or ``None`` when radiation is off.

    If ``g_field`` is omitted, initialize ``G`` to zero with zero-gradient
    boundary conditions. Supply a field to use Marshak or other boundaries.

    Parameters
    ----------
    grid : IGrid
        Mesh that owns the incident radiation and the wall flux.
    config : RadiationConfig or None
        Radiation settings, or ``None`` to leave radiation off.
    g_field : CellField, optional
        Incident radiation ``G`` to store, defaulting to zero with
        ``zeroGradient`` boundaries.

    Returns
    -------
    RadiationState or None
        P1 fields, or ``None`` when the model is off.

    Raises
    ------
    ValueError
        The model is neither ``none`` nor ``P1``.
    """
    if config is None or config.model is RadiationModelType.NONE:
        return None
    if config.model is not RadiationModelType.P1:
        raise ValueError(f"unsupported radiation model {config.model}")
    if g_field is None:
        g_field = CellField.zeros(
            grid,
            dimEnergyFlux,
            name=INCIDENT_RADIATION,
            boundary_conditions={
                name: ZeroGradientBC() for name in grid.patches
            },
        )
    assert_compatible(g_field.dimension, dimEnergyFlux, INCIDENT_RADIATION)
    return RadiationState(
        config=config,
        G=g_field,
        qr=FaceField.filled(grid, dimEnergyFlux, value=0.0, name=QR),
    )


# ---------------------------------------------------------------------------
# Correct G
# ---------------------------------------------------------------------------
class RadiationEquation(IEquation):
    """laplacian(gammaRad,G) - a*G = -4*e*sigma*T^4 - E."""

    def __init__(
        self,
        cfg: RadiationConfig,
        temperature: CellField,
        phi: FaceField,
        scheme: IDiscretization,
        *,
        operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
    ) -> None:
        assert_compatible(temperature.dimension, dimTemperature, "radiation T")
        self.temperature, self.phi, self.scheme = temperature, phi, scheme
        self.operators = {} if operators is None else operators
        like = temperature.data
        a = like.new_full((), cfg.absorptivity)
        e = like.new_full((), cfg.emissivity)
        emission = like.new_full((), cfg.emission_contribution)
        sigma_eff = like.new_full((), cfg.scatter)
        sigma = like.new_full((), cfg.sigma)
        grid = temperature.grid
        gamma_value = 1.0 / torch.clamp(
            3.0 * a + sigma_eff, min=small_like(like)
        )
        gamma = _uniform_scalar(
            grid, gamma_value, dimRadiationDiffusivity, GAMMA_RAD
        )

        self.a, self.e, self.emission, self.sigma = a, e, emission, sigma
        self.gamma, self.gamma_value = gamma, gamma_value

    @property
    def name(self) -> EquationName:
        """Equation identity used to select radiation operator weights."""
        return EquationName.RADIATION

    def correct(self, field: CellField) -> CellField:
        temperature, phi = self.temperature, self.phi
        gamma, sigma = self.gamma, self.sigma
        evaluations = evaluate_local_boundaries(field)
        if field.boundary is not None and not field.calculated:
            for name, condition in field.boundary.patches.items():
                for patch in field.grid.patches[name]:
                    if not patch.num_faces:
                        continue
                    key = (name, patch.kind, patch.side)
                    if isinstance(condition, MarshakRadiationBC):
                        evaluations[key] = condition.evaluate(
                            field,
                            patch,
                            T=temperature,
                            gamma_rad=gamma,
                            sigma=sigma,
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
        if field.name != INCIDENT_RADIATION:
            raise ValueError("radiation requires the field name G")
        assert_compatible(field.dimension, dimEnergyFlux, INCIDENT_RADIATION)
        temperature, scheme = self.temperature, self.scheme
        a, e, emission, sigma = self.a, self.e, self.emission, self.sigma
        g_field, gamma = field, self.gamma
        like, grid = temperature.data, temperature.grid
        t4: Float[Tensor, " C"] = torch.pow(temperature.data, 4)
        rhs: Float[Tensor, " C"] = -(4.0 * e * sigma) * t4 - emission
        terms = {
            laplacian_name(INCIDENT_RADIATION, GAMMA_RAD): scheme.fvm.laplacian(
                gamma, g_field
            ),
            dissipation_name(INCIDENT_RADIATION): FvMatrix.zeros(grid, ()).sp(
                -a.expand_as(like)
            ),
            source_name(INCIDENT_RADIATION): FvMatrix.zeros(
                grid, ()
            ).add_source(grid.cell_volumes * rhs),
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
            Incident radiation ``G`` corrected before assembly.
        dt : float, optional
            Unused time-step width, because this equation has no time
            derivative.
        r_delta_t : Tensor or CellField, optional
            Unused reciprocal local step, because this equation has no
            time derivative.
        memory : CrankNicolsonMemory, optional
            Unused derivative history, because this equation has no
            time derivative.

        Returns
        -------
        FvMatrix
            Weighted sum of the P1 terms.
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
        """Assemble, weight, relax and solve the P1 equation.

        Parameters
        ----------
        field : CellField
            Initial incident radiation whose boundaries are corrected
            before assembly and again on the solved field.
        solution : ISolverProvider
            Solver and relaxation settings selected by ``field.name``.
        dt : float, optional
            Unused time-step width, because this equation has no time
            derivative.
        final : bool, optional
            Select the ``Final`` solver and relaxation entries.
        r_delta_t : Tensor or CellField, optional
            Unused reciprocal local step, because this equation has no
            time derivative.
        memory : CrankNicolsonMemory, optional
            Unused derivative history, because this equation has no
            time derivative.
        grad_mode : SolverGradMode, optional
            ``adjoint`` uses one transposed solve, and ``unrolled``
            records a Krylov iteration.

        Returns
        -------
        EquationResult
            Solved incident radiation, linear-solve report and
            unweighted term matrices.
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


def correct_radiation(
    state: RadiationState,
    temperature: CellField,
    scheme: IDiscretization,
    solution: ISolverProvider,
    phi: FaceField,
    *,
    final: bool,
    operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
    grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
) -> tuple[RadiationState, SolverPerformance]:
    """Solve P1 and refresh ``qr``, selecting weights by ``RADIATION``.

    The unknown and its discretisation and solver settings remain ``G``.
    Zero absorption and emission still leave boundary-driven diffusion.

    Parameters
    ----------
    state : RadiationState
        Previous ``G`` and the P1 coefficients.
    temperature : CellField
        Temperature that drives emission in the P1 equation.
    scheme : IDiscretization
        ``fvSchemes`` used by the ``G`` Laplacian.
    solution : ISolverProvider
        Solver and relaxation settings for ``G``.
    phi : FaceField
        Scalar volume flux used by ``inletOutlet`` boundaries.
    final : bool
        Select the ``Final`` solver and relaxation entries.
    operators : mapping of (equation name, term) to Tensor, optional
        Weights for the radiation terms, leaving unbound terms at one.
    grad_mode : SolverGradMode, optional
        ``adjoint`` uses one transposed solve, and ``unrolled``
        records a Krylov iteration.

    Returns
    -------
    state : RadiationState
        Solved ``G``, wall flux ``qr`` and the diffusion coefficient.
    performance : SolverPerformance
        Linear solve for ``G``.
    """
    equation = RadiationEquation(
        state.config,
        temperature,
        phi,
        scheme,
        operators=operators,
    )
    result = equation.solve(state.G, solution, final=final, grad_mode=grad_mode)
    qr = _boundary_qr(temperature.grid, equation.gamma_value, result.field)
    return replace(
        state, G=result.field, qr=qr, gamma=equation.gamma
    ), result.performance


# ---------------------------------------------------------------------------
# Temperature source
# ---------------------------------------------------------------------------
def temperature_radiation_matrix(
    temperature: CellField,
    state: RadiationState | None,
    heat: BoussinesqConfig,
) -> FvMatrix:
    """``ST`` contribution of radiation to the temperature equation.

    Parameters
    ----------
    temperature : CellField
        Temperature field in the linearised emission.
    state : RadiationState or None
        P1 state supplying ``G``, or ``None`` when there is no source.
    heat : BoussinesqConfig
        Heat settings whose ``rhoCpRef`` scales the source.

    Returns
    -------
    FvMatrix
        Linearised radiation source, or a zero matrix when radiation
        is off.

    Raises
    ------
    ValueError
        The incident-radiation field is not named ``G``.
    """
    zeros = FvMatrix.zeros(temperature.grid, ())
    if state is None or state.config.model is RadiationModelType.NONE:
        return zeros
    if state.G.name != INCIDENT_RADIATION:
        raise ValueError("radiation requires the field name G")
    cfg = state.config
    like = temperature.data
    a = like.new_full((), cfg.absorptivity)
    e = like.new_full((), cfg.emissivity)
    emission = like.new_full((), cfg.emission_contribution)
    sigma = like.new_full((), cfg.sigma)
    rho_cp = like.new_full((), heat.rho_cp_ref)
    t: Float[Tensor, " C"] = temperature.data
    g: Float[Tensor, " C"] = state.G.data
    # RHS source (Ru - Rp T^4)/rhoCp with Sp = -4 Rp T^3/rhoCp and
    # Su = (Ru + 3 Rp T^4)/rhoCp. Assembled on the LHS as +Sp_lhs and
    # +V Su (same pattern as turbulence production / dissipation).
    ru = a * g - emission
    rp = 4.0 * e * sigma
    sp_coeff = 4.0 * rp * torch.pow(t, 3) / rho_cp
    explicit = (ru + 3.0 * rp * torch.pow(t, 4)) / rho_cp
    return zeros.sp(sp_coeff).add_source(
        temperature.grid.cell_volumes * explicit
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _boundary_qr(grid: IGrid, gamma: Tensor, radiation: CellField) -> FaceField:
    """``qr = -gamma * (G_f - G_c) / |d|`` on every boundary face."""
    psi = require_boundary(radiation).psi
    qr = FaceField.zeros(grid, dimEnergyFlux, name=QR)
    for sides in grid.patches.values():
        for patch in sides:
            if patch.num_faces == 0:
                continue
            cell = radiation.data[patch.adj_cells]
            distance = torch.maximum(patch.mag_d, small_like(patch.mag_d))
            face = psi.boundary_side(patch.kind, patch.side)[patch.idx]
            flux = -gamma * (face - cell) / distance
            values = qr.boundary_side(patch.kind, patch.side).clone()
            values[patch.idx] = flux
            qr = qr.with_boundary_side(patch.kind, patch.side, values)
    return qr


def _uniform_scalar(
    grid: IGrid,
    value: Tensor,
    dimension: PhlowerDimensionTensor,
    name: FieldName,
) -> CellField:
    """Create a calculated field with ``value`` in every cell and face."""
    field = CellField.uniform(grid, value, dimension, name=name)
    faces = FaceField.zeros(grid, dimension, name=name).map(
        lambda block: value.expand_as(block)
    )
    return field.as_calculated(field.data, faces, dimension)
