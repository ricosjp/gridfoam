"""Standard and realizable k-epsilon transport with shared field preparation."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.algorithm.result import SolveRecord
from gridfoam.core.fields import CellField, FaceField
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.interfaces import ISolverProvider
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
    ddt_name,
    dilatation_name,
    dissipation_name,
    div_name,
    laplacian_name,
    production_name,
)
from gridfoam.physics.turbulence._tensor import dev_symm, mag_sqr
from gridfoam.physics.turbulence.closure import like_scalar
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.physics.turbulence.transport._assembly import (
    clamp_and_correct,
    correct_dissipation,
    extrapolated,
    lagged_nut,
    pin_wall_cells,
    rebuild_nut_state,
    require_scalar,
    reuse_viscosity,
    solve_transport,
    strain_production,
    velocity_divergence,
    velocity_gradient,
    wall_generation,
)
from gridfoam.physics.turbulence.transport.interfaces import ITurbulenceModel


class KEpsilonTransport(ITurbulenceModel):
    """Transport turbulent kinetic energy and dissipation with k-epsilon."""

    def __init__(
        self,
        config: KEpsilonTurbulence,
        scheme: IDiscretization,
        solution: ISolverProvider,
        *,
        operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
        memories: Mapping[EquationName, CrankNicolsonMemory] | None = None,
    ) -> None:
        self.config = config
        self.scheme = scheme
        self.solution = solution
        self.operators = {} if operators is None else operators
        self.memories = memories

    def momentum_viscosity(
        self,
        state: TurbulenceState,
        velocity: CellField,
        phi: FaceField,
    ) -> TurbulenceState:
        return reuse_viscosity(self.config, state, velocity, phi, self.scheme)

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
        """Advance standard k–ε and refresh eddy viscosity.

        Clamps fields, forms production from the strain and wall law, solves
        the epsilon then k transport equations, and rebuilds
        ``nut = Cmu k^2 / epsilon`` (OpenFOAM ``kEpsilon::correct``).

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
        scheme = self.scheme
        solution = self.solution
        operators = self.operators
        memories = self.memories
        model = self.config
        grad_u = velocity_gradient(velocity, phi, scheme)
        k, epsilon, nut = _prepare_k_epsilon(
            model, velocity, phi, state, grad_u
        )
        div_u = velocity_divergence(phi)
        g_by_nu = strain_production(grad_u)
        generation = wall_generation(
            nut.data * g_by_nu, velocity, state.nu, nut, k, epsilon
        )
        nu = state.nu.data
        c1 = nu.new_full((), model.C1)
        c2 = nu.new_full((), model.C2)
        c3 = nu.new_full((), model.C3)
        sigmak = nu.new_full((), model.sigmak)
        sigma_eps = nu.new_full((), model.sigma_eps)
        epsilon_gamma = extrapolated(
            epsilon, nu + nut.data / sigma_eps, DEPSILON_EFF
        )
        k_gamma = extrapolated(k, nu + nut.data / sigmak, DK_EFF)
        epsilon, fixed = pin_wall_cells(epsilon, phi, nu=state.nu, k=k)
        fvm = scheme.fvm
        zero = FvMatrix.zeros(velocity.grid, ())
        volume = velocity.grid.cell_volumes
        epsilon, epsilon_perf = solve_transport(
            epsilon,
            {
                ddt_name(epsilon.name): fvm.ddt(
                    epsilon,
                    dt,
                    r_delta_t=r_delta_t,
                    memory=None
                    if memories is None
                    else memories.get(EquationName.DISSIPATION_RATE),
                ),
                div_name(epsilon.name): fvm.div(phi, epsilon),
                laplacian_name(
                    epsilon.name, epsilon_gamma.name
                ): -fvm.laplacian(epsilon_gamma, epsilon),
                # C1 G epsilon / k with the G of the k equation, so the
                # two productions agree whatever nut holds.
                production_name(EPSILON): zero.add_source(
                    volume * (c1 * generation * epsilon.data / k.data)
                ),
                dilatation_name(EPSILON): zero.susp(
                    ((2.0 / 3.0) * c1 - c3) * div_u, epsilon.data
                ),
                dissipation_name(EPSILON): zero.sp(c2 * epsilon.data / k.data),
            },
            phi,
            solution,
            operators,
            equation_name=EquationName.DISSIPATION_RATE,
            final=final,
            grad_mode=grad_mode,
            floor=model.epsilon_min,
            correct_boundaries=partial(
                correct_dissipation, phi=phi, nu=state.nu, k=k
            ),
            fixed=fixed,
        )
        k, k_perf = solve_transport(
            k,
            {
                ddt_name(k.name): fvm.ddt(
                    k,
                    dt,
                    r_delta_t=r_delta_t,
                    memory=None
                    if memories is None
                    else memories.get(EquationName.TURBULENT_KINETIC_ENERGY),
                ),
                div_name(k.name): fvm.div(phi, k),
                laplacian_name(k.name, k_gamma.name): -fvm.laplacian(
                    k_gamma, k
                ),
                production_name(K): zero.add_source(volume * (generation)),
                dilatation_name(K): zero.susp((2.0 / 3.0) * div_u, k.data),
                dissipation_name(K): zero.sp(epsilon.data / k.data),
            },
            phi,
            solution,
            operators,
            equation_name=EquationName.TURBULENT_KINETIC_ENERGY,
            final=final,
            grad_mode=grad_mode,
            floor=model.k_min,
        )
        return rebuild_nut_state(
            model,
            state,
            velocity,
            phi,
            k=k,
            epsilon=epsilon,
            gradient=grad_u,
            performances=(
                SolveRecord(epsilon.name, epsilon_perf),
                SolveRecord(k.name, k_perf),
            ),
        )


class RealizableTransport(ITurbulenceModel):
    """Transport k and epsilon with the realizable k-epsilon closure."""

    def __init__(
        self,
        config: RealizableKETurbulence,
        scheme: IDiscretization,
        solution: ISolverProvider,
        *,
        operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
        memories: Mapping[EquationName, CrankNicolsonMemory] | None = None,
    ) -> None:
        self.config = config
        self.scheme = scheme
        self.solution = solution
        self.operators = {} if operators is None else operators
        self.memories = memories

    def momentum_viscosity(
        self,
        state: TurbulenceState,
        velocity: CellField,
        phi: FaceField,
    ) -> TurbulenceState:
        return reuse_viscosity(self.config, state, velocity, phi, self.scheme)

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
        """Advance realizable k–ε with strain-dependent ``C1``.

        Uses the local strain to form ``C1``, solves epsilon then k with the
        realizable destruction term, and rebuilds ``nut``
        (OpenFOAM ``realizableKE::correct``).

        Parameters
        ----------
        velocity : CellField
            Velocity after the pressure correction, used to form the
            strain and ``C1``.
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
        scheme = self.scheme
        solution = self.solution
        operators = self.operators
        memories = self.memories
        model = self.config
        grad_u = velocity_gradient(velocity, phi, scheme)
        k, epsilon, nut = _prepare_k_epsilon(
            model, velocity, phi, state, grad_u
        )
        div_u = velocity_divergence(phi)
        strain = dev_symm(grad_u)
        s2 = 2.0 * mag_sqr(strain)
        mag_s = torch.sqrt(s2)
        eta = mag_s * k.data / epsilon.data
        c1 = torch.maximum(eta / (5.0 + eta), like_scalar(0.43, eta))
        generation = wall_generation(
            nut.data * strain_production(grad_u),
            velocity,
            state.nu,
            nut,
            k,
            epsilon,
        )
        nu = torch.clamp(state.nu.data, min=0.0)
        c2 = state.nu.data.new_full((), model.C2)
        sigmak = state.nu.data.new_full((), model.sigmak)
        sigma_eps = state.nu.data.new_full((), model.sigma_eps)
        epsilon_gamma = extrapolated(
            epsilon, nu + nut.data / sigma_eps, DEPSILON_EFF
        )
        k_gamma = extrapolated(k, nu + nut.data / sigmak, DK_EFF)
        epsilon, fixed = pin_wall_cells(epsilon, phi, nu=state.nu, k=k)
        denominator = k.data + torch.sqrt(
            torch.clamp(nu * epsilon.data, min=0.0)
        )
        fvm = scheme.fvm
        zero = FvMatrix.zeros(velocity.grid, ())
        volume = velocity.grid.cell_volumes
        epsilon, epsilon_perf = solve_transport(
            epsilon,
            {
                ddt_name(epsilon.name): fvm.ddt(
                    epsilon,
                    dt,
                    r_delta_t=r_delta_t,
                    memory=None
                    if memories is None
                    else memories.get(EquationName.DISSIPATION_RATE),
                ),
                div_name(epsilon.name): fvm.div(phi, epsilon),
                laplacian_name(
                    epsilon.name, epsilon_gamma.name
                ): -fvm.laplacian(epsilon_gamma, epsilon),
                production_name(EPSILON): zero.add_source(
                    volume * (c1 * mag_s * epsilon.data)
                ),
                dissipation_name(EPSILON): zero.sp(
                    c2 * epsilon.data / denominator
                ),
            },
            phi,
            solution,
            operators,
            equation_name=EquationName.DISSIPATION_RATE,
            final=final,
            grad_mode=grad_mode,
            floor=model.epsilon_min,
            correct_boundaries=partial(
                correct_dissipation, phi=phi, nu=state.nu, k=k
            ),
            fixed=fixed,
        )
        k, k_perf = solve_transport(
            k,
            {
                ddt_name(k.name): fvm.ddt(
                    k,
                    dt,
                    r_delta_t=r_delta_t,
                    memory=None
                    if memories is None
                    else memories.get(EquationName.TURBULENT_KINETIC_ENERGY),
                ),
                div_name(k.name): fvm.div(phi, k),
                laplacian_name(k.name, k_gamma.name): -fvm.laplacian(
                    k_gamma, k
                ),
                production_name(K): zero.add_source(volume * (generation)),
                dilatation_name(K): zero.susp((2.0 / 3.0) * div_u, k.data),
                dissipation_name(K): zero.sp(epsilon.data / k.data),
            },
            phi,
            solution,
            operators,
            equation_name=EquationName.TURBULENT_KINETIC_ENERGY,
            final=final,
            grad_mode=grad_mode,
            floor=model.k_min,
        )
        return rebuild_nut_state(
            model,
            state,
            velocity,
            phi,
            k=k,
            epsilon=epsilon,
            gradient=grad_u,
            performances=(
                SolveRecord(epsilon.name, epsilon_perf),
                SolveRecord(k.name, k_perf),
            ),
        )


def _prepare_k_epsilon(
    model: KEpsilonTurbulence | RealizableKETurbulence,
    velocity: CellField,
    phi: FaceField,
    state: TurbulenceState,
    gradient: Float[Tensor, " C 3 3"],
) -> tuple[CellField, CellField, CellField]:
    """Clamp k, evaluate epsilon walls with that k, and lag nut."""
    k = clamp_and_correct(require_scalar(state.k, K), model.k_min, phi)
    epsilon = clamp_and_correct(
        require_scalar(state.epsilon, EPSILON),
        model.epsilon_min,
        phi,
        partial(correct_dissipation, phi=phi, nu=state.nu, k=k),
    )
    nut = lagged_nut(
        model,
        state,
        velocity,
        phi,
        gradient,
        k,
        epsilon,
    )
    return k, epsilon, nut
