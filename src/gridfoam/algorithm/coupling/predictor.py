"""Momentum predictor and matrix-only assembly stages.

:class:`MomentumPredictor` solves the momentum predictor;
:class:`MomentumAssembler` builds the same relaxed operator when
``momentumPredictor`` is off.
"""

from __future__ import annotations

import logging
from typing import final, override

from torch import Tensor

from gridfoam.algorithm.coupling.interfaces import IMomentumPredictor
from gridfoam.algorithm.result import Prediction
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.core.fields import CellField, require_boundary
from gridfoam.equation.context import SolvePass, SolverContext
from gridfoam.equation.solve import find_relaxation_factor
from gridfoam.equation.weighted import WeightedEquation
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.performance import SolveRecord
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import BoussinesqConfig
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import TEMPERATURE, VELOCITY
from gridfoam.meta.term_names import buoyancy_name
from gridfoam.physics.flow.momentum import MomentumEquation
from gridfoam.physics.heat.buoyancy import buoyancy_source
from gridfoam.utils.broadcast import broadcast_to

logger = logging.getLogger(__name__)


def momentum_buoyancy(
    temperature: CellField | None,
    heat: BoussinesqConfig | None,
    context: SolverContext,
) -> Tensor | None:
    """Reconstruct buoyancy and apply its momentum operator weight.

    Parameters
    ----------
    temperature : CellField or None
        Temperature. Omitted buoyancy stays absent.
    heat : BoussinesqConfig or None
        Gravity and reference height.
    context : SolverContext
        Surface-normal gradient for the density ratio and the momentum
        operator weights.

    Returns
    -------
    Tensor or None
        Cell buoyancy, or ``None`` when heat is not configured.
    """
    if heat is None or temperature is None:
        return None
    buoyancy = buoyancy_source(temperature, heat, context.scheme)
    weight = context.operators.get((EquationName.MOMENTUM, buoyancy_name()))
    if weight is None:
        return buoyancy
    return weight * buoyancy


def _assemble_momentum(
    state: CouplingState,
    context: SolverContext,
    time: StepTime,
    solve_pass: SolvePass,
) -> tuple[MomentumEquation, CellField, FvMatrix]:
    """Assemble and relax momentum without pressure gradient or buoyancy."""
    equation = MomentumEquation(context.scheme, state.phi, state.nu_eff)
    # Boundary values must match the matrix coefficients.
    velocity = equation.correct(state.velocity)
    matrix = WeightedEquation(equation, context.operators).matrix(
        velocity, state.time_level(time)
    )
    # Keep -grad(p) + buoyancy outside A and H, including relaxation.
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
    the velocity is not solved and buoyancy is not formed.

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
    """Momentum predictor solve with optional Boussinesq buoyancy.

    The pressure gradient and body force are added only on the solved
    matrix; the returned matrix omits them so pressure sees ``A`` and ``H``.

    Parameters
    ----------
    context : SolverContext
        Discretization, solvers and term weights.
    heat : BoussinesqConfig, optional
        Buoyancy settings; ``None`` omits the body force.
    """

    def __init__(
        self,
        context: SolverContext,
        *,
        heat: BoussinesqConfig | None = None,
    ) -> None:
        self.context = context
        self.heat = heat

    @override
    def predict(
        self, state: CouplingState, time: StepTime, solve_pass: SolvePass
    ) -> Prediction:
        context = self.context
        buoyancy = momentum_buoyancy(
            state.fields.get(TEMPERATURE), self.heat, context
        )
        equation, velocity, momentum_matrix = _assemble_momentum(
            state, context, time, solve_pass
        )
        gradient = context.scheme.fvc.grad(state.pressure)
        volume = broadcast_to(velocity.grid.cell_volumes, gradient)
        source = -volume * gradient
        if buoyancy is not None:
            source = source + volume * buoyancy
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
