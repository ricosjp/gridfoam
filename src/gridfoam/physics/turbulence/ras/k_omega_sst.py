"""Menter k-omega SST closure (OpenFOAM ``kOmegaSST``).

The sequence follows OpenFOAM ``kOmegaSSTBase::correct`` (Menter,
Kuntz and Langtry 2003): bound ``k`` and ``omega``, form the production
from the lagged ``nut``, pin the wall cells of ``omega``, solve ``omega``
with the ``F1`` blend and cross diffusion, solve ``k`` with the
production limiter, then rebuild ``nut = a1 k / max(a1 omega, b1 F2 S)``.

The wall distance enters ``F1``, ``F2`` and ``F3`` through ``1/y`` and
``1/y^2``. A cut cell may have its centre on the wall, so the distance is
floored at a small fraction of the cell size. The blending functions
saturate long before that floor, and the floor keeps the gradients
finite.
"""

from __future__ import annotations

from typing import ClassVar, final, override

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.equation.context import SolverContext
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.meta.config.property import KOmegaSSTTurbulence
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import DK_EFF, DOMEGA_EFF, OMEGA, FieldName, K
from gridfoam.meta.term_names import (
    TermName,
    cross_diffusion_name,
    dilatation_name,
    dissipation_name,
    production_name,
)
from gridfoam.physics.flow.viscosity import strain_rate
from gridfoam.physics.turbulence._kinematics import (
    strain_production,
)
from gridfoam.physics.turbulence.closure import TurbulenceClosure
from gridfoam.physics.turbulence.delta import cube_root_vol_delta
from gridfoam.physics.turbulence.eddy_viscosity import require_distance
from gridfoam.physics.turbulence.equation import (
    transport_term_names,
)
from gridfoam.physics.turbulence.info import TurbulenceModelInfo
from gridfoam.physics.turbulence.interfaces import (
    IEddyViscosity,
    ISourceTerms,
    ITurbulenceModel,
    NutInputs,
)
from gridfoam.physics.turbulence.ras.interfaces import (
    ISecondEquation,
    TwoEquationInputs,
    TwoEquationTerms,
)
from gridfoam.physics.turbulence.ras.two_equation import TwoEquationTransport
from gridfoam.physics.turbulence.updater import EddyViscosityUpdater
from gridfoam.utils.dimensions import (
    dimSpecificDissipationRate,
    dimTurbulentKineticEnergy,
)
from gridfoam.utils.safe import small_like

# Wall distance floor as a fraction of the cube-root cell volume.
_DISTANCE_FLOOR = 1.0e-3
# OpenFOAM's lower bound of CDkOmega in F1, in 1/s^2.
_CD_K_OMEGA_MIN = 1.0e-10


@final
class SSTKSourceTerms(ISourceTerms):
    """Limited production, dilatation and dissipation of SST ``k``.

    Parameters
    ----------
    config : KOmegaSSTTurbulence
        ``betaStar`` and ``c1``.
    generation : Tensor
        Production ``G`` per cell, wall cells included.
    divergence : Tensor
        ``div(phi)`` per cell.
    omega : CellField
        Specific dissipation just solved.
    """

    TERM_NAMES: ClassVar[frozenset[TermName]] = frozenset(
        {production_name(K), dilatation_name(K), dissipation_name(K)}
    )

    def __init__(
        self,
        config: KOmegaSSTTurbulence,
        generation: Float[Tensor, " C"],
        divergence: Float[Tensor, " C"],
        omega: CellField,
    ) -> None:
        self.config = config
        self.generation = generation
        self.divergence = divergence
        self.omega = omega

    @property
    @override
    def term_names(self) -> frozenset[TermName]:
        return self.TERM_NAMES

    @override
    def terms(self, field: CellField) -> dict[TermName, FvMatrix]:
        model = self.config
        omega = self.omega.data
        beta_star = omega.new_full((), model.beta_star)
        # Pk = min(G, c1 betaStar k omega).
        limit = model.c1 * beta_star * field.data * omega
        production = torch.minimum(self.generation, limit)
        zero = FvMatrix.zeros(field.grid, ())
        volume = field.grid.cell_volumes
        return {
            production_name(K): zero.add_source(volume * production),
            dilatation_name(K): zero.susp(
                (2.0 / 3.0) * self.divergence, field.data
            ),
            dissipation_name(K): zero.sp(beta_star * omega),
        }


@final
class OmegaSourceTerms(ISourceTerms):
    """Production, dilatation, dissipation and cross diffusion of ``omega``.

    Parameters
    ----------
    config : KOmegaSSTTurbulence
        ``a1``, ``b1``, ``c1`` and ``betaStar``.
    blend : SSTBlend
        ``F1``-blended coefficients and the fields fixed before the solve.
    """

    TERM_NAMES: ClassVar[frozenset[TermName]] = frozenset(
        {
            production_name(OMEGA),
            dilatation_name(OMEGA),
            dissipation_name(OMEGA),
            cross_diffusion_name(OMEGA),
        }
    )

    def __init__(self, config: KOmegaSSTTurbulence, blend: SSTBlend) -> None:
        self.config = config
        self.blend = blend

    @property
    @override
    def term_names(self) -> frozenset[TermName]:
        return self.TERM_NAMES

    @override
    def terms(self, field: CellField) -> dict[TermName, FvMatrix]:
        model, blend = self.config, self.blend
        omega = field.data
        beta_star = omega.new_full((), model.beta_star)
        # GbyNu = min(GbyNu0, (c1/a1) betaStar omega max(a1 omega, b1 F23 S)).
        bound = (
            (model.c1 / model.a1)
            * beta_star
            * omega
            * torch.maximum(
                model.a1 * omega, model.b1 * blend.f23 * blend.strain
            )
        )
        g_by_nu = torch.minimum(blend.g_by_nu0, bound)
        zero = FvMatrix.zeros(field.grid, ())
        volume = field.grid.cell_volumes
        safe = torch.maximum(omega, small_like(omega))
        return {
            production_name(OMEGA): zero.add_source(
                volume * blend.gamma * g_by_nu
            ),
            dilatation_name(OMEGA): zero.susp(
                (2.0 / 3.0) * blend.gamma * blend.divergence, omega
            ),
            dissipation_name(OMEGA): zero.sp(blend.beta * omega),
            # (1 - F1) CDkOmega on the right, as SuSp((F1 - 1) CD / omega).
            cross_diffusion_name(OMEGA): zero.susp(
                (blend.f1 - 1.0) * blend.cross / safe, omega
            ),
        }


@final
class SSTBlend:
    """``F1``, ``F23`` and the blended coefficients of one correction.

    Parameters
    ----------
    config : KOmegaSSTTurbulence
        Inner (``1``) and outer (``2``) coefficients.
    k : Tensor
        Bounded turbulent kinetic energy.
    omega : Tensor
        Bounded specific dissipation.
    nu : Tensor
        Molecular viscosity.
    distance : Tensor
        Floored wall distance.
    cross : Tensor
        ``CDkOmega = 2 alphaOmega2 grad(k) . grad(omega) / omega``.
    gradient : Tensor
        ``grad(U)`` of shape ``(cells, 3, 3)``.
    divergence : Tensor
        ``div(phi)`` per cell.
    """

    def __init__(
        self,
        config: KOmegaSSTTurbulence,
        *,
        k: Float[Tensor, " C"],
        omega: Float[Tensor, " C"],
        nu: Float[Tensor, " C"],
        distance: Float[Tensor, " C"],
        cross: Float[Tensor, " C"],
        gradient: Float[Tensor, " C 3 3"],
        divergence: Float[Tensor, " C"],
    ) -> None:
        self.f1 = blending_f1(config, k, omega, nu, distance, cross)
        self.f23 = blending_f23(config, k, omega, nu, distance)
        self.gamma = _blend(self.f1, config.gamma1, config.gamma2)
        self.beta = _blend(self.f1, config.beta1, config.beta2)
        self.alpha_k = _blend(self.f1, config.alpha_k1, config.alpha_k2)
        self.alpha_omega = _blend(
            self.f1, config.alpha_omega1, config.alpha_omega2
        )
        self.cross = cross
        self.strain = strain_rate(gradient)
        self.g_by_nu0 = strain_production(gradient)
        self.divergence = divergence


def blending_f1(
    config: KOmegaSSTTurbulence,
    k: Float[Tensor, " C"],
    omega: Float[Tensor, " C"],
    nu: Float[Tensor, " C"],
    distance: Float[Tensor, " C"],
    cross: Float[Tensor, " C"],
) -> Float[Tensor, " C"]:
    """``F1``: one near the wall (k-omega), zero in the free stream.

    Parameters
    ----------
    config : KOmegaSSTTurbulence
        ``betaStar`` and ``alphaOmega2``.
    k : Tensor
        Turbulent kinetic energy.
    omega : Tensor
        Specific dissipation.
    nu : Tensor
        Molecular viscosity.
    distance : Tensor
        Floored wall distance.
    cross : Tensor
        ``CDkOmega``.

    Returns
    -------
    Tensor
        ``tanh(arg1^4)`` per cell.
    """
    # Menter's constants as in OpenFOAM kOmegaSSTBase::F1. The cap of 10
    # only keeps arg1^4 finite: tanh is already 1 there.
    y2 = distance * distance
    cross_plus = torch.clamp(cross, min=_CD_K_OMEGA_MIN)
    near = torch.maximum(
        torch.sqrt(k) / (config.beta_star * omega * distance),
        500.0 * nu / (y2 * omega),
    )
    outer = (4.0 * config.alpha_omega2) * k / (cross_plus * y2)
    argument = torch.clamp(torch.minimum(near, outer), max=10.0)
    return torch.tanh(argument**4)


def blending_f23(
    config: KOmegaSSTTurbulence,
    k: Float[Tensor, " C"],
    omega: Float[Tensor, " C"],
    nu: Float[Tensor, " C"],
    distance: Float[Tensor, " C"],
) -> Float[Tensor, " C"]:
    """``F2``, times ``F3`` when the rough-wall switch is on.

    Parameters
    ----------
    config : KOmegaSSTTurbulence
        ``betaStar`` and ``F3``.
    k : Tensor
        Turbulent kinetic energy.
    omega : Tensor
        Specific dissipation.
    nu : Tensor
        Molecular viscosity.
    distance : Tensor
        Floored wall distance.

    Returns
    -------
    Tensor
        ``F2`` or ``F2 F3`` per cell.
    """
    # Menter's constants as in OpenFOAM kOmegaSSTBase::F2 and F3. The caps
    # of 100 and 10 only keep the powers finite: tanh is already 1 there.
    y2 = distance * distance
    viscous = 500.0 * nu / (y2 * omega)
    argument = torch.clamp(
        torch.maximum(
            2.0 * torch.sqrt(k) / (config.beta_star * omega * distance),
            viscous,
        ),
        max=100.0,
    )
    f2 = torch.tanh(argument**2)
    if not config.f3:
        return f2
    argument3 = torch.clamp(150.0 * nu / (omega * y2), max=10.0)
    return f2 * (1.0 - torch.tanh(argument3**4))


def floored_distance(
    wall_distance: Float[Tensor, " C"] | None, nu: CellField
) -> Float[Tensor, " C"]:
    """Wall distance, floored at a small fraction of the cell size.

    Parameters
    ----------
    wall_distance : Tensor or None
        Distance of each cell centre to the nearest wall.
    nu : CellField
        Supplies the grid, dtype and device.

    Returns
    -------
    Tensor
        ``max(y, 1e-3 V^(1/3))``.

    Raises
    ------
    ValueError
        The distance is missing or is not one value per cell.
    """
    distance = require_distance(wall_distance, nu)
    size = cube_root_vol_delta(nu.grid.cell_volumes).to(distance)
    return torch.maximum(distance, _DISTANCE_FLOOR * size)


def _blend(f1: Tensor, inner: float, outer: float) -> Tensor:
    return f1 * (inner - outer) + outer


@final
class KOmegaSSTEddyViscosity(IEddyViscosity):
    """``nut = a1 k / max(a1 omega, b1 F2 S)``.

    Parameters
    ----------
    config : KOmegaSSTTurbulence
        ``a1``, ``b1``, ``betaStar`` and ``F3``.
    """

    def __init__(self, config: KOmegaSSTTurbulence) -> None:
        self.config = config

    @override
    def evaluate(self, inputs: NutInputs) -> Float[Tensor, " C"]:
        model = self.config
        k = inputs.field(K, dimTurbulentKineticEnergy).data
        omega = inputs.field(OMEGA, dimSpecificDissipationRate).data
        nu = inputs.nu.data
        distance = floored_distance(inputs.wall_distance, inputs.nu)
        safe_omega = torch.maximum(omega, small_like(omega))
        f23 = blending_f23(model, k, safe_omega, nu, distance)
        strain = strain_rate(inputs.require_gradient())
        denominator = torch.maximum(
            model.a1 * safe_omega, model.b1 * f23 * strain
        )
        return model.a1 * k / denominator


@final
class OmegaEquation(ISecondEquation):
    """Omega as the second field of the SST closure.

    The diffusivities and both source sets use the ``F1`` blend, which
    needs the bounded ``k`` and ``omega``, the wall distance and the
    ``CDkOmega`` cross diffusion.

    Parameters
    ----------
    config : KOmegaSSTTurbulence
        Model coefficients and bounds.
    scheme : IDiscretization
        Gradient scheme of the cross-diffusion term.
    """

    def __init__(
        self, config: KOmegaSSTTurbulence, scheme: IDiscretization
    ) -> None:
        self.config = config
        self.scheme = scheme

    @property
    @override
    def field(self) -> FieldName:
        return OMEGA

    @property
    @override
    def equation(self) -> EquationName:
        return EquationName.SPECIFIC_DISSIPATION_RATE

    @property
    @override
    def diffusivity(self) -> FieldName:
        return DOMEGA_EFF

    @property
    @override
    def floor(self) -> float:
        return self.config.omega_min

    @property
    @override
    def k_floor(self) -> float:
        return self.config.k_min

    @override
    def terms(self, inputs: TwoEquationInputs) -> TwoEquationTerms:
        model, scheme = self.config, self.scheme
        state, k, omega = inputs.state, inputs.k, inputs.second
        nut = inputs.nut.data
        dot = torch.sum(scheme.fvc.grad(k) * scheme.fvc.grad(omega), dim=-1)
        cross = 2.0 * model.alpha_omega2 * dot / omega.data
        blend = SSTBlend(
            model,
            k=k.data,
            omega=omega.data,
            nu=state.nu.data,
            distance=floored_distance(state.wall_distance, state.nu),
            cross=cross,
            gradient=inputs.gradient,
            divergence=inputs.divergence,
        )
        return TwoEquationTerms(
            second_diffusivity=blend.alpha_omega * nut,
            k_diffusivity=blend.alpha_k * nut,
            second_sources=OmegaSourceTerms(model, blend),
        )

    @override
    def k_sources(
        self, inputs: TwoEquationInputs, solved: CellField
    ) -> ISourceTerms:
        return SSTKSourceTerms(
            self.config, inputs.generation, inputs.divergence, solved
        )


def _sst_transport(
    config: KOmegaSSTTurbulence,
    context: SolverContext,
    updater: EddyViscosityUpdater,
) -> ITurbulenceModel:
    """Run k-omega SST on the shared two-equation sequence."""
    omega = OmegaEquation(config, context.scheme)
    return TwoEquationTransport(omega, context, updater)


K_OMEGA_SST = TurbulenceClosure(
    KOmegaSSTTurbulence,
    TurbulenceModelInfo(
        transported=(K, OMEGA),
        dimensions={
            K: dimTurbulentKineticEnergy,
            OMEGA: dimSpecificDissipationRate,
        },
        needs_wall_distance=True,
        needs_gradient=True,
        terms={
            EquationName.TURBULENT_KINETIC_ENERGY: transport_term_names(
                K, DK_EFF, SSTKSourceTerms.TERM_NAMES
            ),
            EquationName.SPECIFIC_DISSIPATION_RATE: transport_term_names(
                OMEGA, DOMEGA_EFF, OmegaSourceTerms.TERM_NAMES
            ),
        },
    ),
    KOmegaSSTEddyViscosity,
    _sst_transport,
)
