"""Shared sequence of the two-equation RAS closures.

k-epsilon and k-omega SST follow the same OpenFOAM ``correct`` order:
bound ``k`` and the second field, evaluate the second field's wall cells
with the bounded ``k``, lag ``nut``, form the wall-corrected production,
pin the wall cells, solve the second field, solve ``k``, then rebuild
``nut``. :class:`TwoEquationTransport` runs that order once; an
:class:`~gridfoam.physics.turbulence.ras.interfaces.ISecondEquation`
strategy supplies what differs between the
closures: the second field, both diffusivities and both source sets.
"""

from __future__ import annotations

from typing import final, override

from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolvePass, SolverContext, TimeLevel
from gridfoam.equation.weighted import WeightedEquation
from gridfoam.linalg.performance import SolveRecord
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import DK_EFF, K
from gridfoam.physics.turbulence._fields import (
    InletOutletBoundary,
    clamp_and_correct,
    extrapolated,
    require_scalar,
)
from gridfoam.physics.turbulence._kinematics import (
    strain_production,
    velocity_divergence,
    velocity_gradient,
)
from gridfoam.physics.turbulence._wall import (
    WallCellBoundary,
    pin_wall_cells,
    wall_generation,
)
from gridfoam.physics.turbulence.equation import TurbulenceTransportEquation
from gridfoam.physics.turbulence.interfaces import ITurbulenceModel
from gridfoam.physics.turbulence.ras.interfaces import (
    ISecondEquation,
    TwoEquationInputs,
)
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.physics.turbulence.updater import EddyViscosityUpdater

_DEFAULT_PASS = SolvePass()
_STEADY = TimeLevel()


@final
class TwoEquationTransport(ITurbulenceModel):
    """Second field then ``k`` transport of a two-equation RAS closure.

    Parameters
    ----------
    second : ISecondEquation
        Closure-specific field, diffusivities and sources.
    context : SolverContext
        Discretization, solvers and term weights.
    updater : EddyViscosityUpdater
        ``nut`` refresh of the closure.
    """

    def __init__(
        self,
        second: ISecondEquation,
        context: SolverContext,
        updater: EddyViscosityUpdater,
    ) -> None:
        self.second = second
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
        solve_pass: SolvePass = _DEFAULT_PASS,
        time: TimeLevel = _STEADY,
    ) -> TurbulenceState:
        """Advance the second field and ``k``, then refresh ``nut``.

        Parameters
        ----------
        velocity : CellField
            Velocity after the pressure correction, used to form the
            strain.
        phi : FaceField
            Scalar volume flux for convection and inlet/outlet correction.
        state : TurbulenceState
            Previous ``k``, second field, ``nut``, the molecular
            viscosity and, when needed, the wall distance.
        solve_pass : SolvePass, optional
            ``Final`` entries and the differentiation of the solves.
        time : TimeLevel, optional
            Step width, local time steps and the histories of the
            transported fields. The default is steady.

        Returns
        -------
        TurbulenceState
            Updated ``k`` and second field, rebuilt ``nut`` and
            ``nu_eff``, and the linear-solve records.
        """
        second, context = self.second, self.context
        name = second.field
        grad_u = velocity_gradient(velocity, phi, context.scheme)
        # Bound k, evaluate the second field's walls with that k, lag nut.
        k_boundary = InletOutletBoundary(phi)
        k = clamp_and_correct(
            require_scalar(state.get(K), K), second.k_floor, k_boundary
        )
        walls = WallCellBoundary(phi, state.nu, k)
        field = clamp_and_correct(
            require_scalar(state.get(name), name), second.floor, walls
        )
        bounded = state.with_transported({K: k, name: field})
        nut = self.updater.lagged(bounded, velocity, phi, grad_u)
        generation = wall_generation(
            nut.data * strain_production(grad_u),
            velocity,
            state.nu,
            nut,
            k,
            field,
        )
        inputs = TwoEquationInputs(
            state,
            grad_u,
            velocity_divergence(phi),
            k,
            field,
            nut,
            generation,
        )
        terms = second.terms(inputs)
        nu = state.nu.data
        field_gamma = extrapolated(
            field, nu + terms.second_diffusivity, second.diffusivity
        )
        k_gamma = extrapolated(k, nu + terms.k_diffusivity, DK_EFF)
        field, fixed = pin_wall_cells(field, walls)
        second_equation = TurbulenceTransportEquation(
            second.equation,
            context,
            phi,
            field_gamma,
            terms.second_sources,
            boundary=walls,
        )
        solved = WeightedEquation(second_equation, context.operators).solve(
            field,
            context.solution,
            solve_pass,
            time,
            fixed=fixed,
            floor=second.floor,
        )
        field = solved.field
        k_equation = TurbulenceTransportEquation(
            EquationName.TURBULENT_KINETIC_ENERGY,
            context,
            phi,
            k_gamma,
            second.k_sources(inputs, field),
            boundary=k_boundary,
        )
        solved_k = WeightedEquation(k_equation, context.operators).solve(
            k, context.solution, solve_pass, time, floor=second.k_floor
        )
        k = solved_k.field
        return self.updater.rebuild(
            state,
            velocity,
            phi,
            transported={K: k, name: field},
            gradient=grad_u,
            records=(
                SolveRecord(name, solved.performance),
                SolveRecord(K, solved_k.performance),
            ),
        )
