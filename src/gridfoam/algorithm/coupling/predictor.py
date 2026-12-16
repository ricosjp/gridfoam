"""Momentum predictor and matrix-only assembly stages.

:class:`MomentumPredictor` solves the momentum predictor;
:class:`MomentumAssembler` builds the same relaxed operator when
``momentumPredictor`` is off.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import final, override

from gridfoam.algorithm.coupling.interfaces import (
    IBodyForce,
    IMomentumPredictor,
)
from gridfoam.algorithm.result import Prediction
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.core.fields import CellField, require_boundary
from gridfoam.equation.context import SolvePass, SolverContext
from gridfoam.equation.solve import find_relaxation_factor
from gridfoam.equation.weighted import WeightedEquation
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.performance import SolveRecord
from gridfoam.linalg.solve import solve
from gridfoam.meta.field_names import VELOCITY
from gridfoam.physics.flow.momentum import MomentumEquation
from gridfoam.utils.broadcast import broadcast_to

logger = logging.getLogger(__name__)


def _assemble_momentum(
    state: CouplingState,
    context: SolverContext,
    time: StepTime,
    solve_pass: SolvePass,
) -> tuple[MomentumEquation, CellField, FvMatrix]:
    """Assemble and relax momentum without pressure gradient or forces."""
    equation = MomentumEquation(context.scheme, state.phi, state.nu_eff)
    # Boundary values must match the matrix coefficients.
    velocity = equation.correct(state.velocity)
    matrix = WeightedEquation(equation, context.operators).matrix(
        velocity, state.time_level(time)
    )
    # Keep -grad(p) + body forces outside A and H, including relaxation.
    factor = find_relaxation_factor(
        context.solution.relaxation_factors.equations,
        velocity.name or VELOCITY,
        final=solve_pass.final,
    )
    if factor is not None:
        matrix = matrix.relaxed(factor, velocity.data)
    return equation, velocity, matrix


@final
class MomentumAssembler(IMomentumPredictor):
    """Momentum matrix only, for ``momentumPredictor no``.

    The pressure equation reads ``H`` and ``A`` from the relaxed matrix;
    the velocity is not solved and no body force is formed.

    Parameters
    ----------
    context : SolverContext
        Discretization, relaxation and term weights.
    """

    def __init__(self, context: SolverContext) -> None:
        self.context = context

    @override
    def predict(
        self, state: CouplingState, time: StepTime, solve_pass: SolvePass
    ) -> Prediction:
        _, velocity, matrix = _assemble_momentum(
            state, self.context, time, solve_pass
        )
        return Prediction(velocity, matrix, ())


@final
class MomentumPredictor(IMomentumPredictor):
    """Momentum predictor solve with optional body forces.

    The pressure gradient and body forces are added only on the solved
    matrix; the returned matrix omits them so pressure sees ``A`` and ``H``.

    Parameters
    ----------
    context : SolverContext
        Discretization, solvers and term weights.
    body_forces : sequence of IBodyForce, optional
        Forces added to the solved matrix, such as buoyancy.
    """

    def __init__(
        self,
        context: SolverContext,
        *,
        body_forces: Sequence[IBodyForce] = (),
    ) -> None:
        self.context = context
        self.body_forces = tuple(body_forces)

    @override
    def predict(
        self, state: CouplingState, time: StepTime, solve_pass: SolvePass
    ) -> Prediction:
        context = self.context
        forces = [
            force
            for body_force in self.body_forces
            if (force := body_force.momentum_source(state)) is not None
        ]
        equation, velocity, momentum_matrix = _assemble_momentum(
            state, context, time, solve_pass
        )
        gradient = context.scheme.fvc.grad(state.pressure)
        volume = broadcast_to(velocity.grid.cell_volumes, gradient)
        source = -volume * gradient
        for force in forces:
            source = source + volume * force
        predictor_matrix = momentum_matrix.add_source(source)
        boundary = require_boundary(velocity)
        predictor_matrix = predictor_matrix.with_fixed_values(
            boundary.fixed_cells, boundary.fixed_values
        )
        name = velocity.name or VELOCITY
        logger.info("Solving for %s", name)
        values, performance = solve(
            predictor_matrix,
            context.solution.solver(name, final=solve_pass.final),
            velocity.data,
            grad_mode=solve_pass.grad_mode,
        )
        performance.log(name)
        velocity = equation.correct(velocity.with_data(values))
        return Prediction(
            velocity, momentum_matrix, (SolveRecord(name, performance),)
        )
