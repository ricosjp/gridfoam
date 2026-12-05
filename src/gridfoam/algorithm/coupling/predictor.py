"""Momentum predictor and the viscosity and body force it reads.

:class:`TurbulentViscosity` implements the viscosity stage of
:mod:`gridfoam.algorithm.coupling.interfaces`. The predictor stage is
:class:`MomentumPredictor`, or :class:`MomentumAssembler` when
``momentumPredictor`` is off.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import override

from jaxtyping import Float
from torch import Tensor

from gridfoam.algorithm.coupling.interfaces import (
    IMomentumPredictor,
    IViscosityStage,
)
from gridfoam.algorithm.result import Prediction
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.core.fields import CellField, FaceField, require_boundary
from gridfoam.equation.context import SolvePass, SolverContext
from gridfoam.equation.solve import find_relaxation_factor
from gridfoam.equation.weighted import WeightedEquation
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.performance import SolveRecord, SolveRecords
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import BoussinesqConfig
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import TEMPERATURE, VELOCITY
from gridfoam.meta.term_names import buoyancy_name
from gridfoam.physics.flow.momentum import MomentumEquation
from gridfoam.physics.heat.buoyancy import buoyancy_source
from gridfoam.physics.turbulence.interfaces import ITurbulenceModel
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.utils.broadcast import broadcast_to

logger = logging.getLogger(__name__)


def viscosity_for_momentum(
    nu_eff: CellField,
    turbulence_model: ITurbulenceModel | None,
    turbulence_state: TurbulenceState | None,
    velocity: CellField,
    phi: FaceField,
) -> tuple[TurbulenceState | None, CellField]:
    """Return the viscosity the momentum equation should use.

    A turbulence model replaces ``nu_eff`` with the state's effective
    viscosity. Without a model or a state, ``nu_eff`` is unchanged.

    Parameters
    ----------
    nu_eff : CellField
        Viscosity supplied by the caller.
    turbulence_model : ITurbulenceModel or None
        Model stored on the driver.
    turbulence_state : TurbulenceState or None
        Fields carried from the previous correction.
    velocity : CellField
        Velocity used to form the eddy viscosity.
    phi : FaceField
        Flux used to form the eddy viscosity.

    Returns
    -------
    turbulence_state : TurbulenceState or None
        State after ``momentum_viscosity``, or the state that was passed.
    nu_eff : CellField
        Viscosity for the momentum predictor.
    """
    if turbulence_model is None or turbulence_state is None:
        return turbulence_state, nu_eff
    turbulence_state = turbulence_model.momentum_viscosity(
        turbulence_state, velocity, phi
    )
    assert turbulence_state.nu_eff is not None
    return turbulence_state, turbulence_state.nu_eff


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


def assemble_momentum(
    state: CouplingState,
    context: SolverContext,
    time: StepTime,
    solve_pass: SolvePass,
) -> tuple[MomentumEquation, CellField, FvMatrix]:
    """Relaxed momentum matrix without the pressure gradient or buoyancy.

    ``H`` and ``A`` of the pressure equation come from this matrix.
    Named terms are weighted before relaxation. Operator weights use the
    fixed ``MOMENTUM`` equation name.

    Parameters
    ----------
    state : CouplingState
        Velocity, whose boundaries are corrected before assembly, the
        convecting flux and the effective viscosity.
    context : SolverContext
        Discretisation, relaxation, term weights under the fixed
        ``MOMENTUM`` name and the momentum history.
    time : StepTime
        Step widths; ``dt=None`` omits the time derivative.
    solve_pass : SolvePass
        Selects the ``Final`` relaxation entry.

    Returns
    -------
    equation : MomentumEquation
        Equation that assembled the matrix.
    velocity : CellField
        Boundary-corrected velocity.
    matrix : FvMatrix
        Relaxed operator.
    """
    equation = MomentumEquation(context.scheme, state.phi, state.nu_eff)
    # Boundary values must match the matrix coefficients.
    velocity = equation.correct(state.velocity)
    # Convection, diffusion and ddt. Pressure and buoyancy are not in it.
    matrix = WeightedEquation(equation, context.operators).matrix(
        velocity,
        dt=time.dt,
        r_delta_t=time.r_delta_t,
        memory=context.memory(EquationName.MOMENTUM),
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


def solve_momentum_predictor(
    state: CouplingState,
    context: SolverContext,
    time: StepTime,
    solve_pass: SolvePass,
    *,
    buoyancy: Float[Tensor, "C 3"] | None = None,
) -> tuple[CellField, FvMatrix, SolveRecords]:
    """Solve the momentum predictor on the relaxed momentum matrix.

    The pressure gradient and the Boussinesq body force are added only
    on the matrix that is solved; the returned matrix is the one from
    :func:`assemble_momentum`.

    Parameters
    ----------
    state : CouplingState
        Velocity, pressure, convecting flux and effective viscosity. The
        pressure gradient is a source of the predictor only.
    context : SolverContext
        Discretisation, velocity solver and relaxation, term weights
        under the fixed ``MOMENTUM`` name and the momentum history.
    time : StepTime
        Step widths; ``dt=None`` omits the time derivative.
    solve_pass : SolvePass
        ``Final`` entries and the differentiation of the solve.
    buoyancy : Tensor, optional
        Cell body force added only on the matrix that is solved.

    Returns
    -------
    velocity : CellField
        Solved, boundary-corrected velocity.
    matrix : FvMatrix
        Relaxed operator without the pressure gradient or buoyancy.
    records : tuple of SolveRecord
        The predictor solve.
    """
    equation, velocity, momentum_matrix = assemble_momentum(
        state, context, time, solve_pass
    )
    # A U = H(U) - grad(p) + buoyancy. Sources are integrated over V.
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
    return velocity, momentum_matrix, (SolveRecord(name, performance),)


class TurbulentViscosity(IViscosityStage):
    """Take ``nu_eff`` from the turbulence model when one is configured.

    Parameters
    ----------
    turbulence_model : ITurbulenceModel or None
        Model that forms the effective viscosity. ``None`` keeps the
        state's ``nu_eff``.
    """

    def __init__(self, turbulence_model: ITurbulenceModel | None) -> None:
        self.turbulence_model = turbulence_model

    @override
    def apply(self, state: CouplingState) -> CouplingState:
        turbulence_state, nu_eff = viscosity_for_momentum(
            state.nu_eff,
            self.turbulence_model,
            state.turbulence_state,
            state.velocity,
            state.phi,
        )
        return replace(state, nu_eff=nu_eff, turbulence_state=turbulence_state)


class MomentumAssembler(IMomentumPredictor):
    """Momentum matrix only, for ``momentumPredictor no``.

    The pressure equation reads ``H`` and ``A`` from the relaxed matrix;
    the velocity is not solved and buoyancy is not formed.

    Parameters
    ----------
    context : SolverContext
        Discretisation, relaxation, term weights and the momentum history.
    """

    def __init__(self, context: SolverContext) -> None:
        self.context = context

    @override
    def predict(
        self, state: CouplingState, time: StepTime, solve_pass: SolvePass
    ) -> Prediction:
        _, velocity, matrix = assemble_momentum(
            state, self.context, time, solve_pass
        )
        return Prediction(velocity, matrix, ())


class MomentumPredictor(IMomentumPredictor):
    """Momentum predictor solve with optional Boussinesq buoyancy.

    Parameters
    ----------
    context : SolverContext
        Discretisation, solvers, term weights and the momentum history.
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
        velocity, matrix, records = solve_momentum_predictor(
            state, context, time, solve_pass, buoyancy=buoyancy
        )
        return Prediction(velocity, matrix, records)
