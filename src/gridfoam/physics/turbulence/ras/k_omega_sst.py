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

from functools import partial
from typing import ClassVar, final, override

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolverContext
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.performance import SolveRecord
from gridfoam.meta.config.property import KOmegaSSTTurbulence
from gridfoam.meta.enums import EquationName, SolverGradMode
from gridfoam.meta.field_names import DK_EFF, DOMEGA_EFF, OMEGA, K
from gridfoam.meta.term_names import (
    TermName,
    cross_diffusion_name,
    dilatation_name,
    dissipation_name,
    production_name,
)
from gridfoam.physics.turbulence._fields import (
    clamp_and_correct,
    extrapolated,
    require_scalar,
)
from gridfoam.physics.turbulence._kinematics import (
    strain_production,
    velocity_divergence,
    velocity_gradient,
)
from gridfoam.physics.turbulence._tensor import mag_sqr, symm
from gridfoam.physics.turbulence._wall import (
    correct_wall_cells,
    pin_wall_cells,
    wall_generation,
)
from gridfoam.physics.turbulence.closure import TurbulenceClosure
from gridfoam.physics.turbulence.delta import cube_root_vol_delta
from gridfoam.physics.turbulence.eddy_viscosity import require_distance
from gridfoam.physics.turbulence.equation import (
    TurbulenceTransportEquation,
    transport_term_names,
)
from gridfoam.physics.turbulence.info import TurbulenceModelInfo
from gridfoam.physics.turbulence.interfaces import (
    IEddyViscosity,
    ISourceTerms,
    ITurbulenceModel,
    NutInputs,
)
from gridfoam.physics.turbulence.state import TurbulenceState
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


def strain_rate(gradient: Float[Tensor, " C 3 3"]) -> Float[Tensor, " C"]:
    """``S = sqrt(2 |symm(grad(U))|^2)``, zero without strain.

    Parameters
    ----------
    gradient : Tensor
        ``grad(U)`` of shape ``(cells, 3, 3)``.

    Returns
    -------
    Tensor
        Strain-rate magnitude per cell.
    """
    s2 = 2.0 * mag_sqr(symm(gradient))
    # sqrt has an infinite slope at zero; keep the gradient finite there.
    positive = s2 > 0
    safe = torch.where(positive, s2, torch.ones_like(s2))
    return torch.where(positive, torch.sqrt(safe), torch.zeros_like(s2))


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
class KOmegaSSTTransport(ITurbulenceModel):
    """Omega then k transport of the SST closure.

    Parameters
    ----------
    config : KOmegaSSTTurbulence
        Model coefficients and bounds.
    context : SolverContext
        Discretisation, solvers, term weights and time histories.
    updater : EddyViscosityUpdater
        ``nut`` refresh of the closure.
    """

    def __init__(
        self,
        config: KOmegaSSTTurbulence,
        context: SolverContext,
        updater: EddyViscosityUpdater,
    ) -> None:
        self.config = config
        self.context = context
        self.updater = updater

    @override
    def momentum_viscosity(
        self,
        state: TurbulenceState,
        velocity: CellField,
        phi: FaceField,
    ) -> TurbulenceState:
        return self.updater.momentum_viscosity(state, velocity, phi)

    @override
    def correct(
        self,
        velocity: CellField,
        phi: FaceField,
        state: TurbulenceState,
        *,
        dt: float | None = None,
        r_delta_t: Tensor | CellField | None = None,
        final: bool = False,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    ) -> TurbulenceState:
        """Advance k-omega SST and refresh the eddy viscosity.

        Parameters
        ----------
        velocity : CellField
            Velocity after the pressure correction, used to form the
            strain.
        phi : FaceField
            Scalar volume flux for convection and inlet/outlet correction.
        state : TurbulenceState
            Previous ``k``, ``omega``, ``nut``, the molecular viscosity
            and the wall distance.
        dt : float, optional
            Time-step width passed to ``ddt``, or ``None`` to omit it.
        r_delta_t : Tensor or CellField, optional
            Cell-wise inverse time steps for ``localEuler``.
        final : bool, optional
            Select the ``Final`` solver and relaxation entries.
        grad_mode : SolverGradMode, optional
            ``adjoint`` uses one transposed solve, and ``unrolled``
            records a Krylov iteration.

        Returns
        -------
        TurbulenceState
            Updated ``k`` and ``omega``, rebuilt ``nut`` and ``nu_eff``,
            and the linear-solve records.
        """
        model, context = self.config, self.context
        scheme = context.scheme
        grad_u = velocity_gradient(velocity, phi, scheme)
        k = clamp_and_correct(require_scalar(state.get(K), K), model.k_min, phi)
        walls = partial(correct_wall_cells, phi=phi, nu=state.nu, k=k)
        omega = clamp_and_correct(
            require_scalar(state.get(OMEGA), OMEGA), model.omega_min, phi, walls
        )
        bounded = state.with_transported({K: k, OMEGA: omega})
        nut = self.updater.lagged(bounded, velocity, phi, grad_u)
        nu = state.nu.data
        divergence = velocity_divergence(phi)
        generation = wall_generation(
            nut.data * strain_production(grad_u),
            velocity,
            state.nu,
            nut,
            k,
            omega,
        )
        dot = torch.sum(scheme.fvc.grad(k) * scheme.fvc.grad(omega), dim=-1)
        cross = 2.0 * model.alpha_omega2 * dot / omega.data
        blend = SSTBlend(
            model,
            k=k.data,
            omega=omega.data,
            nu=nu,
            distance=floored_distance(state.wall_distance, state.nu),
            cross=cross,
            gradient=grad_u,
            divergence=divergence,
        )
        omega_gamma = extrapolated(
            omega, nu + blend.alpha_omega * nut.data, DOMEGA_EFF
        )
        k_gamma = extrapolated(k, nu + blend.alpha_k * nut.data, DK_EFF)
        omega, fixed = pin_wall_cells(omega, phi, nu=state.nu, k=k)
        omega_equation = TurbulenceTransportEquation(
            EquationName.SPECIFIC_DISSIPATION_RATE,
            context,
            phi,
            omega_gamma,
            OmegaSourceTerms(model, blend),
            floor=model.omega_min,
            boundary=walls,
            fixed=fixed,
        )
        solved_omega = omega_equation.solve(
            omega,
            context.solution,
            dt=dt,
            final=final,
            r_delta_t=r_delta_t,
            memory=context.memory(EquationName.SPECIFIC_DISSIPATION_RATE),
            grad_mode=grad_mode,
        )
        omega, omega_perf = solved_omega.field, solved_omega.performance
        k_equation = TurbulenceTransportEquation(
            EquationName.TURBULENT_KINETIC_ENERGY,
            context,
            phi,
            k_gamma,
            SSTKSourceTerms(model, generation, divergence, omega),
            floor=model.k_min,
        )
        solved_k = k_equation.solve(
            k,
            context.solution,
            dt=dt,
            final=final,
            r_delta_t=r_delta_t,
            memory=context.memory(EquationName.TURBULENT_KINETIC_ENERGY),
            grad_mode=grad_mode,
        )
        k, k_perf = solved_k.field, solved_k.performance
        return self.updater.rebuild(
            state,
            velocity,
            phi,
            transported={K: k, OMEGA: omega},
            gradient=grad_u,
            performances=(
                SolveRecord(omega.name, omega_perf),
                SolveRecord(k.name, k_perf),
            ),
        )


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
    KOmegaSSTTransport,
)
