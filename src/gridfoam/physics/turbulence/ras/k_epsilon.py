"""Standard and realizable k-epsilon closures.

Both models solve epsilon then k with the same convection, diffusion,
wall treatment and k equation. :class:`KEpsilonTransport` runs that
sequence; each closure injects its epsilon sources and ``nut`` formula.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import ClassVar, final, override

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.algorithm.result import SolveRecord
from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolverContext
from gridfoam.fv.matrix import FvMatrix
from gridfoam.meta.config.property import (
    KEpsilonTurbulence,
    RealizableKETurbulence,
)
from gridfoam.meta.enums import EquationName, SolverGradMode
from gridfoam.meta.field_names import (
    DEPSILON_EFF,
    DK_EFF,
    EPSILON,
    K,
)
from gridfoam.meta.term_names import (
    TermName,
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
from gridfoam.physics.turbulence._tensor import (
    dev_symm,
    double_dot,
    mag_sqr,
    skew,
)
from gridfoam.physics.turbulence._wall import (
    correct_dissipation,
    pin_wall_cells,
    wall_generation,
)
from gridfoam.physics.turbulence.closure import TurbulenceClosure
from gridfoam.physics.turbulence.eddy_viscosity import (
    IEddyViscosity,
    NutInputs,
    like_scalar,
)
from gridfoam.physics.turbulence.equation import (
    ISourceTerms,
    TurbulenceTransportEquation,
    transport_term_names,
)
from gridfoam.physics.turbulence.info import TurbulenceModelInfo
from gridfoam.physics.turbulence.interfaces import ITurbulenceModel
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.physics.turbulence.updater import EddyViscosityUpdater
from gridfoam.utils.dimensions import (
    dimTurbulentDissipationRate,
    dimTurbulentKineticEnergy,
)
from gridfoam.utils.safe import small_like


@dataclass(frozen=True)
class EpsilonSourceInputs:
    """Fields an epsilon source reads, fixed before the epsilon solve.

    Attributes
    ----------
    gradient : Tensor
        ``grad(U)`` of shape ``(cells, 3, 3)``.
    divergence : Tensor
        ``div(phi)`` per cell.
    k : CellField
        Bounded turbulent kinetic energy.
    generation : Tensor
        Production ``G`` of the k equation, wall cells included.
    nu : Tensor
        Molecular viscosity per cell.
    """

    gradient: Float[Tensor, " C 3 3"]
    divergence: Float[Tensor, " C"]
    k: CellField
    generation: Float[Tensor, " C"]
    nu: Float[Tensor, " C"]


@final
class KSourceTerms(ISourceTerms):
    """Production, dilatation and dissipation of the k equation.

    Parameters
    ----------
    generation : Tensor
        Production ``G`` per cell, wall cells included.
    divergence : Tensor
        ``div(phi)`` per cell.
    epsilon : CellField
        Dissipation just solved.
    """

    TERM_NAMES: ClassVar[frozenset[TermName]] = frozenset(
        {production_name(K), dilatation_name(K), dissipation_name(K)}
    )

    def __init__(
        self,
        generation: Float[Tensor, " C"],
        divergence: Float[Tensor, " C"],
        epsilon: CellField,
    ) -> None:
        self.generation = generation
        self.divergence = divergence
        self.epsilon = epsilon

    @property
    @override
    def term_names(self) -> frozenset[TermName]:
        return self.TERM_NAMES

    @override
    def terms(self, field: CellField) -> dict[TermName, FvMatrix]:
        zero = FvMatrix.zeros(field.grid, ())
        volume = field.grid.cell_volumes
        return {
            production_name(K): zero.add_source(volume * self.generation),
            dilatation_name(K): zero.susp(
                (2.0 / 3.0) * self.divergence, field.data
            ),
            dissipation_name(K): zero.sp(self.epsilon.data / field.data),
        }


@final
class StandardEpsilonSources(ISourceTerms):
    """Epsilon sources of standard k-epsilon (OpenFOAM ``kEpsilon``).

    Parameters
    ----------
    config : KEpsilonTurbulence
        ``C1``, ``C2`` and ``C3``.
    inputs : EpsilonSourceInputs
        Fields fixed before the epsilon solve.
    """

    TERM_NAMES: ClassVar[frozenset[TermName]] = frozenset(
        {
            production_name(EPSILON),
            dilatation_name(EPSILON),
            dissipation_name(EPSILON),
        }
    )

    def __init__(
        self, config: KEpsilonTurbulence, inputs: EpsilonSourceInputs
    ) -> None:
        self.config = config
        self.inputs = inputs

    @property
    @override
    def term_names(self) -> frozenset[TermName]:
        return self.TERM_NAMES

    @override
    def terms(self, field: CellField) -> dict[TermName, FvMatrix]:
        model, inputs = self.config, self.inputs
        nu = inputs.nu
        c1 = nu.new_full((), model.C1)
        c2 = nu.new_full((), model.C2)
        c3 = nu.new_full((), model.C3)
        k, epsilon = inputs.k.data, field.data
        zero = FvMatrix.zeros(field.grid, ())
        volume = field.grid.cell_volumes
        return {
            # C1 G epsilon / k with the G of the k equation, so the two
            # productions agree whatever nut holds.
            production_name(EPSILON): zero.add_source(
                volume * (c1 * inputs.generation * epsilon / k)
            ),
            dilatation_name(EPSILON): zero.susp(
                ((2.0 / 3.0) * c1 - c3) * inputs.divergence, epsilon
            ),
            dissipation_name(EPSILON): zero.sp(c2 * epsilon / k),
        }


@final
class RealizableEpsilonSources(ISourceTerms):
    """Epsilon sources of realizable k-epsilon (``realizableKE``).

    Parameters
    ----------
    config : RealizableKETurbulence
        ``C2``.
    inputs : EpsilonSourceInputs
        Fields fixed before the epsilon solve.
    """

    TERM_NAMES: ClassVar[frozenset[TermName]] = frozenset(
        {production_name(EPSILON), dissipation_name(EPSILON)}
    )

    def __init__(
        self, config: RealizableKETurbulence, inputs: EpsilonSourceInputs
    ) -> None:
        self.config = config
        self.inputs = inputs

    @property
    @override
    def term_names(self) -> frozenset[TermName]:
        return self.TERM_NAMES

    @override
    def terms(self, field: CellField) -> dict[TermName, FvMatrix]:
        model, inputs = self.config, self.inputs
        k, epsilon = inputs.k.data, field.data
        mag_s = torch.sqrt(2.0 * mag_sqr(dev_symm(inputs.gradient)))
        eta = mag_s * k / epsilon
        c1 = torch.maximum(eta / (5.0 + eta), like_scalar(0.43, eta))
        c2 = inputs.nu.new_full((), model.C2)
        nu = torch.clamp(inputs.nu, min=0.0)
        denominator = k + torch.sqrt(torch.clamp(nu * epsilon, min=0.0))
        zero = FvMatrix.zeros(field.grid, ())
        volume = field.grid.cell_volumes
        return {
            production_name(EPSILON): zero.add_source(
                volume * (c1 * mag_s * epsilon)
            ),
            dissipation_name(EPSILON): zero.sp(c2 * epsilon / denominator),
        }


type EpsilonSourcesFactory = Callable[[EpsilonSourceInputs], ISourceTerms]


@final
class KEpsilonEddyViscosity(IEddyViscosity):
    """``nut = Cmu k^2 / epsilon``.

    Parameters
    ----------
    config : KEpsilonTurbulence
        ``Cmu``.
    """

    def __init__(self, config: KEpsilonTurbulence) -> None:
        self.config = config

    @override
    def evaluate(self, inputs: NutInputs) -> Float[Tensor, " C"]:
        k = inputs.field(K, dimTurbulentKineticEnergy).data
        epsilon = inputs.field(EPSILON, dimTurbulentDissipationRate).data
        return k.new_full((), self.config.Cmu) * k * k / epsilon


@final
class RealizableEddyViscosity(IEddyViscosity):
    """``nut = Cmu k^2 / epsilon`` with the realizable ``Cmu``.

    Parameters
    ----------
    config : RealizableKETurbulence
        ``A0``.
    """

    def __init__(self, config: RealizableKETurbulence) -> None:
        self.config = config

    @override
    def evaluate(self, inputs: NutInputs) -> Float[Tensor, " C"]:
        k = inputs.field(K, dimTurbulentKineticEnergy).data
        epsilon = inputs.field(EPSILON, dimTurbulentDissipationRate).data
        grad = inputs.require_gradient()
        strain = dev_symm(grad)
        s2 = 2.0 * mag_sqr(strain)
        mag_s = torch.sqrt(s2)
        triple = double_dot(torch.matmul(strain, strain), strain)
        w = (2.0 * math.sqrt(2.0)) * triple / (mag_s * s2 + small_like(s2))
        phis = torch.acos(torch.clamp(math.sqrt(6.0) * w, -1.0, 1.0)) / 3.0
        as_ = math.sqrt(6.0) * torch.cos(phis)
        us = torch.sqrt(s2 / 2.0 + mag_sqr(skew(grad)))
        cmu = 1.0 / (k.new_full((), self.config.A0) + as_ * us * k / epsilon)
        return cmu * k * k / epsilon


@final
class KEpsilonTransport(ITurbulenceModel):
    """Epsilon then k transport of the k-epsilon closures.

    The sequence follows OpenFOAM ``kEpsilon::correct``: bound the
    fields, form ``G`` from the lagged ``nut`` and the wall law, pin the
    epsilon wall cells, solve epsilon, solve k, then rebuild ``nut``.
    Standard and realizable k-epsilon differ only in ``epsilon_sources``
    and in the ``nut`` formula of ``updater``. Both fields are solved as
    :class:`TurbulenceTransportEquation` instances.

    Parameters
    ----------
    config : KEpsilonTurbulence or RealizableKETurbulence
        Bounds and diffusion coefficients shared by both closures.
    context : SolverContext
        Discretisation, solvers, term weights and time histories.
    updater : EddyViscosityUpdater
        ``nut`` refresh of the closure.
    epsilon_sources : callable
        Builds the epsilon sources from the fields fixed before the
        epsilon solve.
    """

    def __init__(
        self,
        config: KEpsilonTurbulence | RealizableKETurbulence,
        context: SolverContext,
        updater: EddyViscosityUpdater,
        epsilon_sources: EpsilonSourcesFactory,
    ) -> None:
        self.config = config
        self.context = context
        self.updater = updater
        self.epsilon_sources = epsilon_sources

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
        """Advance k-epsilon and refresh the eddy viscosity.

        Parameters
        ----------
        velocity : CellField
            Velocity after the pressure correction, used to form the
            strain.
        phi : FaceField
            Scalar volume flux for convection and inlet/outlet correction.
        state : TurbulenceState
            Previous ``k``, ``epsilon``, ``nut`` and molecular viscosity.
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
            Updated ``k`` and ``epsilon``, rebuilt ``nut`` and
            ``nu_eff``, and the linear-solve records.
        """
        model = self.config
        grad_u = velocity_gradient(velocity, phi, self.context.scheme)
        # Bound k, evaluate the epsilon walls with that k, and lag nut.
        k = clamp_and_correct(require_scalar(state.get(K), K), model.k_min, phi)
        epsilon = clamp_and_correct(
            require_scalar(state.get(EPSILON), EPSILON),
            model.epsilon_min,
            phi,
            partial(correct_dissipation, phi=phi, nu=state.nu, k=k),
        )
        bounded = state.with_transported({K: k, EPSILON: epsilon})
        nut = self.updater.lagged(bounded, velocity, phi, grad_u)
        generation = wall_generation(
            nut.data * strain_production(grad_u),
            velocity,
            state.nu,
            nut,
            k,
            epsilon,
        )
        nu = state.nu.data
        sigmak = nu.new_full((), model.sigmak)
        sigma_eps = nu.new_full((), model.sigma_eps)
        epsilon_gamma = extrapolated(
            epsilon, nu + nut.data / sigma_eps, DEPSILON_EFF
        )
        k_gamma = extrapolated(k, nu + nut.data / sigmak, DK_EFF)
        epsilon, fixed = pin_wall_cells(epsilon, phi, nu=state.nu, k=k)
        div_u = velocity_divergence(phi)
        context = self.context
        epsilon_equation = TurbulenceTransportEquation(
            EquationName.DISSIPATION_RATE,
            context,
            phi,
            epsilon_gamma,
            self.epsilon_sources(
                EpsilonSourceInputs(grad_u, div_u, k, generation, nu)
            ),
            floor=model.epsilon_min,
            boundary=partial(correct_dissipation, phi=phi, nu=state.nu, k=k),
            fixed=fixed,
        )
        solved_epsilon = epsilon_equation.solve(
            epsilon,
            context.solution,
            dt=dt,
            final=final,
            r_delta_t=r_delta_t,
            memory=context.memory(EquationName.DISSIPATION_RATE),
            grad_mode=grad_mode,
        )
        epsilon, epsilon_perf = solved_epsilon.field, solved_epsilon.performance
        k_equation = TurbulenceTransportEquation(
            EquationName.TURBULENT_KINETIC_ENERGY,
            context,
            phi,
            k_gamma,
            KSourceTerms(generation, div_u, epsilon),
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
            transported={K: k, EPSILON: epsilon},
            gradient=grad_u,
            performances=(
                SolveRecord(epsilon.name, epsilon_perf),
                SolveRecord(k.name, k_perf),
            ),
        )


K_EPSILON = TurbulenceClosure(
    KEpsilonTurbulence,
    TurbulenceModelInfo(
        transported=(K, EPSILON),
        dimensions={
            K: dimTurbulentKineticEnergy,
            EPSILON: dimTurbulentDissipationRate,
        },
        terms={
            EquationName.TURBULENT_KINETIC_ENERGY: transport_term_names(
                K, DK_EFF, KSourceTerms.TERM_NAMES
            ),
            EquationName.DISSIPATION_RATE: transport_term_names(
                EPSILON, DEPSILON_EFF, StandardEpsilonSources.TERM_NAMES
            ),
        },
    ),
    KEpsilonEddyViscosity,
    lambda config, context, updater: KEpsilonTransport(
        config, context, updater, partial(StandardEpsilonSources, config)
    ),
)

REALIZABLE_KE = TurbulenceClosure(
    RealizableKETurbulence,
    TurbulenceModelInfo(
        transported=(K, EPSILON),
        dimensions={
            K: dimTurbulentKineticEnergy,
            EPSILON: dimTurbulentDissipationRate,
        },
        needs_gradient=True,
        terms={
            EquationName.TURBULENT_KINETIC_ENERGY: transport_term_names(
                K, DK_EFF, KSourceTerms.TERM_NAMES
            ),
            EquationName.DISSIPATION_RATE: transport_term_names(
                EPSILON, DEPSILON_EFF, RealizableEpsilonSources.TERM_NAMES
            ),
        },
    ),
    RealizableEddyViscosity,
    lambda config, context, updater: KEpsilonTransport(
        config, context, updater, partial(RealizableEpsilonSources, config)
    ),
)
