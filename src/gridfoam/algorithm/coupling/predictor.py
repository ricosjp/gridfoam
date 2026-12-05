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
from gridfoam.equation.context import SolverContext
from gridfoam.equation.solve import find_relaxation_factor
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.performance import SolveRecord
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import BoussinesqConfig
from gridfoam.meta.enums import EquationName, SolverGradMode
from gridfoam.meta.field_names import TEMPERATURE, VELOCITY
from gridfoam.meta.term_names import OperatorWeights, buoyancy_name
from gridfoam.physics.flow.momentum import MomentumEquation
from gridfoam.physics.heat.buoyancy import buoyancy_source
from gridfoam.physics.turbulence.interfaces import ITurbulenceModel
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.utils.broadcast import broadcast_to

logger = logging.getLogger(__name__)


def viscosity_for_momentum(
    nu_eff: CellField | float,
    turbulence_model: ITurbulenceModel | None,
    turbulence_state: TurbulenceState | None,
    velocity: CellField,
    phi: FaceField,
) -> tuple[TurbulenceState | None, CellField | float]:
    """Return the viscosity the momentum equation should use.

    A turbulence model replaces ``nu_eff`` with the state's effective
    viscosity. Without a model or a state, ``nu_eff`` is unchanged.

    Parameters
    ----------
    nu_eff : CellField or float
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
    nu_eff : CellField or float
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
    scheme: IDiscretization,
    operators: OperatorWeights,
) -> Tensor | None:
    """Reconstruct buoyancy and apply its momentum operator weight.

    Parameters
    ----------
    temperature : CellField or None
        Temperature. Omitted buoyancy stays absent.
    heat : BoussinesqConfig or None
        Gravity and reference height.
    scheme : IDiscretization
        Surface-normal gradient for the density ratio.
    operators : mapping
        Weights keyed by ``(equation name, term name)``.

    Returns
    -------
    Tensor or None
        Cell buoyancy, or ``None`` when heat is not configured.
    """
    if heat is None or temperature is None:
        return None
    buoyancy = buoyancy_source(temperature, heat, scheme)
    weight = operators.get((EquationName.MOMENTUM, buoyancy_name()))
    if weight is None:
        return buoyancy
    return weight * buoyancy


def assemble_momentum(
    velocity: CellField,
    phi: FaceField,
    nu_eff: CellField | float,
    context: SolverContext,
    time: StepTime,
    *,
    final: bool,
) -> tuple[MomentumEquation, CellField, FvMatrix]:
    """Relaxed momentum matrix without the pressure gradient or buoyancy.

    ``H`` and ``A`` of the pressure equation come from this matrix.
    Named terms are weighted before relaxation. Operator weights use the
    fixed ``MOMENTUM`` equation name.

    Parameters
    ----------
    velocity : CellField
        Momentum unknown whose boundaries are corrected before assembly.
    phi : FaceField
        Convecting flux used to assemble momentum.
    nu_eff : CellField or float
        Effective kinematic viscosity of the momentum equation.
    context : SolverContext
        Discretisation, relaxation, term weights under the fixed
        ``MOMENTUM`` name and the momentum history.
    time : StepTime
        Step widths; ``dt=None`` omits the time derivative.
    final : bool
        Select the ``Final`` relaxation entry.

    Returns
    -------
    equation : MomentumEquation
        Equation that assembled the matrix.
    velocity : CellField
        Boundary-corrected velocity.
    matrix : FvMatrix
        Relaxed operator.
    """
    equation = MomentumEquation(
        context.scheme, phi, nu_eff, operators=context.operators
    )
    # Boundary values must match the matrix coefficients.
    velocity = equation.correct(velocity)
    # Convection, diffusion and ddt. Pressure and buoyancy are not in it.
    matrix = equation.matrix(
        velocity,
        dt=time.dt,
        r_delta_t=time.r_delta_t,
        memory=context.memory(EquationName.MOMENTUM),
    )
    # Keep -grad(p) + buoyancy outside A and H, including relaxation.
    factor = find_relaxation_factor(
        context.solution.relaxation_factors.equations,
        velocity.name or VELOCITY,
        final=final,
    )
    if factor is not None:
        matrix = matrix.relaxed(factor, velocity.data)
    return equation, velocity, matrix


def solve_momentum_predictor(
    velocity: CellField,
    pressure: CellField,
    phi: FaceField,
    nu_eff: CellField | float,
    context: SolverContext,
    time: StepTime,
    *,
    final: bool,
    buoyancy: Float[Tensor, "C 3"] | None = None,
    grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
) -> tuple[CellField, FvMatrix, list[SolveRecord]]:
    """Solve the momentum predictor on the relaxed momentum matrix.

    The pressure gradient and the Boussinesq body force are added only
    on the matrix that is solved; the returned matrix is the one from
    :func:`assemble_momentum`.

    Parameters
    ----------
    velocity : CellField
        Momentum unknown whose boundaries are corrected before assembly.
    pressure : CellField
        Pressure whose gradient is a source of the predictor only.
    phi : FaceField
        Convecting flux used to assemble momentum.
    nu_eff : CellField or float
        Effective kinematic viscosity of the momentum equation.
    context : SolverContext
        Discretisation, velocity solver and relaxation, term weights
        under the fixed ``MOMENTUM`` name and the momentum history.
    time : StepTime
        Step widths; ``dt=None`` omits the time derivative.
    final : bool
        Select the ``Final`` solver and relaxation entries.
    buoyancy : Tensor, optional
        Cell body force added only on the matrix that is solved.
    grad_mode : SolverGradMode, optional
        ``adjoint`` uses one transposed solve; ``unrolled`` records the
        Krylov iteration.

    Returns
    -------
    velocity : CellField
        Solved, boundary-corrected velocity.
    matrix : FvMatrix
        Relaxed operator without the pressure gradient or buoyancy.
    records : list of SolveRecord
        The predictor solve.
    """
    equation, velocity, momentum_matrix = assemble_momentum(
        velocity, phi, nu_eff, context, time, final=final
    )
    # A U = H(U) - grad(p) + buoyancy. Sources are integrated over V.
    gradient = context.scheme.fvc.grad(pressure)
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
        context.solution.solver(name, final=final),
        velocity.data,
        grad_mode=grad_mode,
    )
    performance.log(name)
    velocity = equation.correct(velocity.with_data(values))
    return velocity, momentum_matrix, [SolveRecord(name, performance)]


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
        self,
        state: CouplingState,
        time: StepTime,
        *,
        final: bool,
        grad_mode: SolverGradMode,
    ) -> Prediction:
        _, velocity, matrix = assemble_momentum(
            state.velocity,
            state.phi,
            state.nu_eff,
            self.context,
            time,
            final=final,
        )
        return Prediction(velocity, matrix, [])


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
        self,
        state: CouplingState,
        time: StepTime,
        *,
        final: bool,
        grad_mode: SolverGradMode,
    ) -> Prediction:
        context = self.context
        buoyancy = momentum_buoyancy(
            state.fields.get(TEMPERATURE),
            self.heat,
            context.scheme,
            context.operators,
        )
        velocity, matrix, records = solve_momentum_predictor(
            state.velocity,
            state.pressure,
            state.phi,
            state.nu_eff,
            context,
            time,
            final=final,
            buoyancy=buoyancy,
            grad_mode=grad_mode,
        )
        return Prediction(velocity, matrix, records)
