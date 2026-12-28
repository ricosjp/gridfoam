"""Single-region P1 radiation for Boussinesq heat transfer.

Follows OpenFOAM ``radiationModels::P1``, written with a positive
diagonal so ``FvMatrix.relaxed`` and SPD preconditioners (such as
``DIC``) apply directly:

``-laplacian(gamma, G) + Sp(a, G) = 4 e sigma T^4 + E``

with ``gamma = 1 / max(3 a + sigmaEff, SMALL)``. The temperature source is
the OpenFOAM ``ST(rhoCpRef, T)`` linearization of ``T^4``. Coefficients
come from the radiation and heat configuration. The ``G`` equation
accepts operator weights on ``laplacian(gammaRad, G)``,
``dissipation(G)`` and ``source(G)``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import final

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.boundary.conditions.basic import ZeroGradientBC
from gridfoam.boundary.conditions.interfaces import BoundaryInputs
from gridfoam.boundary.correct import (
    correct_coupled_boundary,
)
from gridfoam.core.fields import CellField, FaceField, require_boundary
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.equation.context import SolvePass, SolverContext, TimeLevel
from gridfoam.equation.interfaces import IEquation
from gridfoam.equation.weighted import WeightedEquation
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.performance import SolverPerformance
from gridfoam.meta.config.property import (
    BoussinesqConfig,
    RadiationConfig,
    active_radiation,
)
from gridfoam.meta.enums import (
    EquationName,
    RadiationModelType,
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
    """Cached P1 fields for one grid.

    Attributes
    ----------
    config : RadiationConfig
        Model settings used to solve for incident radiation.
    G : CellField
        Incident radiation at the cells.
    qr : FaceField
        Radiative heat flux on boundary faces, initially zero.
    gamma : CellField or None
        Radiation diffusivity from the latest solve, absent before it.
    """

    config: RadiationConfig
    G: CellField
    qr: FaceField
    gamma: CellField | None = None


_STEADY = TimeLevel()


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
    config = active_radiation(config)
    if config is None:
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
@final
class RadiationEquation(IEquation):
    """-laplacian(gammaRad,G) + a*G = 4*e*sigma*T^4 + E."""

    def __init__(
        self,
        cfg: RadiationConfig,
        temperature: CellField,
        phi: FaceField,
        scheme: IDiscretization,
    ) -> None:
        assert_compatible(temperature.dimension, dimTemperature, "radiation T")
        self.temperature, self.phi, self.scheme = temperature, phi, scheme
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
        return correct_coupled_boundary(
            field,
            BoundaryInputs(
                phi=phi, temperature=temperature, gamma_rad=gamma, sigma=sigma
            ),
        )

    def assemble(
        self, field: CellField, time: TimeLevel = _STEADY
    ) -> dict[TermName, FvMatrix]:
        if field.name != INCIDENT_RADIATION:
            raise ValueError("radiation requires the field name G")
        assert_compatible(field.dimension, dimEnergyFlux, INCIDENT_RADIATION)
        temperature, scheme = self.temperature, self.scheme
        a, e, emission, sigma = self.a, self.e, self.emission, self.sigma
        g_field, gamma = field, self.gamma
        like, grid = temperature.data, temperature.grid
        t4: Float[Tensor, " C"] = torch.pow(temperature.data, 4)
        rhs: Float[Tensor, " C"] = (4.0 * e * sigma) * t4 + emission
        terms = {
            laplacian_name(
                INCIDENT_RADIATION, GAMMA_RAD
            ): -scheme.fvm.laplacian(gamma, g_field),
            dissipation_name(INCIDENT_RADIATION): FvMatrix.zeros(grid, ()).sp(
                a.expand_as(like)
            ),
            source_name(INCIDENT_RADIATION): FvMatrix.zeros(
                grid, ()
            ).add_source(grid.cell_volumes * rhs),
        }
        return terms


def correct_radiation(
    state: RadiationState,
    temperature: CellField,
    phi: FaceField,
    context: SolverContext,
    solve_pass: SolvePass,
) -> tuple[RadiationState, SolverPerformance]:
    """Solve P1 and refresh ``qr``, selecting weights by ``RADIATION``.

    The unknown and its discretization and solver settings remain ``G``.
    Zero absorption and emission still leave boundary-driven diffusion.

    Parameters
    ----------
    state : RadiationState
        Previous ``G`` and the P1 coefficients.
    temperature : CellField
        Temperature that drives emission in the P1 equation.
    phi : FaceField
        Scalar volume flux used by ``inletOutlet`` boundaries.
    context : SolverContext
        ``G`` discretization, solver and relaxation, and the weights of
        the radiation terms.
    solve_pass : SolvePass
        ``Final`` entries and the differentiation of the solve.

    Returns
    -------
    state : RadiationState
        Solved ``G``, wall flux ``qr`` and the diffusion coefficient.
    performance : SolverPerformance
        Linear solve for ``G``.
    """
    equation = RadiationEquation(state.config, temperature, phi, context.scheme)
    result = WeightedEquation(equation, context.operators).solve(
        state.G, context.solution, solve_pass
    )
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
        Temperature field in the linearized emission.
    state : RadiationState or None
        P1 state supplying ``G``, or ``None`` when there is no source.
    heat : BoussinesqConfig
        Heat settings whose ``rhoCpRef`` scales the source.

    Returns
    -------
    FvMatrix
        Linearized radiation source, or a zero matrix when radiation
        is off.

    Raises
    ------
    ValueError
        The incident-radiation field is not named ``G``.
    """
    zeros = FvMatrix.zeros(temperature.grid, ())
    if state is None or active_radiation(state.config) is None:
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
            face = psi.on_patch(patch)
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
