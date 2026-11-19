"""Momentum predictor and the viscosity and body force it reads.

:class:`TurbulentViscosity` implements the viscosity stage and
:class:`MomentumPredictor` the predictor stage of
:mod:`gridfoam.algorithm.coupling.interfaces`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace
from typing import override

from jaxtyping import Float
from torch import Tensor

from gridfoam.algorithm.coupling.interfaces import (
    IMomentumPredictor,
    IViscosityStage,
    Prediction,
)
from gridfoam.algorithm.result import SolveRecord
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.core.fields import CellField, FaceField, require_boundary
from gridfoam.equation.helper import find_relaxation_factor
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import BoussinesqConfig
from gridfoam.meta.enums import EquationName, SolverGradMode
from gridfoam.meta.field_names import TEMPERATURE, VELOCITY
from gridfoam.meta.term_names import TermName, buoyancy_name
from gridfoam.physics.flow.momentum import MomentumEquation
from gridfoam.physics.heat.boussinesq import buoyancy_source
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.physics.turbulence.transport.interfaces import ITurbulenceModel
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
    operators: Mapping[tuple[EquationName, TermName], Tensor],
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


def solve_momentum_predictor(
    velocity: CellField,
    pressure: CellField,
    phi: FaceField,
    nu_eff: CellField | float,
    scheme: IDiscretization,
    solution: ISolverProvider,
    *,
    final: bool,
    predictor: bool,
    dt: float | None,
    r_delta_t: Float[Tensor, " C"] | CellField | None = None,
    memory: CrankNicolsonMemory | None = None,
    operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
    buoyancy: Float[Tensor, "C 3"] | None = None,
    grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
) -> tuple[CellField, FvMatrix, list[SolveRecord]]:
    """Relaxed momentum matrix, and the optional predictor solve.

    The pressure gradient and the Boussinesq body force are added only
    on the matrix that is solved.  ``H`` and ``A`` keep the relaxed
    operator without those sources.  Named terms are weighted before
    that relaxation.
    Operator weights use the fixed ``MOMENTUM`` equation name.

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
    scheme : IDiscretization
        ``fvSchemes`` lookup for the momentum equation.
    solution : ISolverProvider
        Solver and equation relaxation selected by the velocity name.
    final : bool
        Select the ``Final`` solver and relaxation entries.
    predictor : bool
        Whether to solve the predictor, still returning the relaxed matrix.
    dt : float or None
        Time-step width, or ``None`` to omit the time derivative.
    r_delta_t : Tensor or CellField, optional
        Cell-wise inverse time steps for ``localEuler``.
    memory : CrankNicolsonMemory, optional
        Persistent derivative history for momentum.
    operators : mapping of (equation name, term) to Tensor, optional
        Weights applied under the fixed ``MOMENTUM`` equation name.
    buoyancy : Tensor, optional
        Cell body force added only on the matrix that is solved.
    grad_mode : SolverGradMode, optional
        ``adjoint`` uses one transposed solve; ``unrolled`` records the
        Krylov iteration.

    Returns
    -------
    velocity : CellField
        Boundary-corrected velocity, solved when ``predictor`` is true.
    matrix : FvMatrix
        Relaxed operator without the pressure gradient or buoyancy.
    records : list of SolveRecord
        The predictor solve, or an empty list when it is skipped.
    """
    equation = MomentumEquation(scheme, phi, nu_eff, operators=operators)
    # Boundary values must match the matrix coefficients.
    velocity = equation.correct(velocity)
    # Convection, diffusion and ddt. Pressure and buoyancy are not in it.
    momentum_matrix = equation.matrix(
        velocity,
        dt=dt,
        r_delta_t=r_delta_t,
        memory=memory,
    )
    # Keep -grad(p) + buoyancy outside A and H, including relaxation.
    factor = find_relaxation_factor(
        solution.relaxation_factors.equations,
        velocity.name or VELOCITY,
        final=final,
    )
    if factor is not None:
        momentum_matrix = momentum_matrix.relaxed(factor, velocity.data)
    records: list[SolveRecord] = []
    # The pressure equation still needs this matrix when the solve is off.
    if not predictor:
        return velocity, momentum_matrix, records
    # A U = H(U) - grad(p) + buoyancy. Sources are integrated over V.
    gradient = scheme.fvc.grad(pressure)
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
        solution.solver(name, final=final),
        velocity.data,
        grad_mode=grad_mode,
    )
    performance.log(name)
    velocity = equation.correct(velocity.with_data(values))
    records.append(SolveRecord(velocity.name or VELOCITY, performance))
    return velocity, momentum_matrix, records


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


class MomentumPredictor(IMomentumPredictor):
    """Momentum matrix with optional Boussinesq buoyancy on the predictor.

    Parameters
    ----------
    scheme : IDiscretization
        ``fvSchemes`` lookup.
    solution : ISolverProvider
        Linear solvers and relaxation factors.
    predictor : bool
        Solve the predictor (``momentumPredictor``), or only assemble.
    heat : BoussinesqConfig, optional
        Buoyancy settings; ``None`` omits the body force.
    operators : mapping, optional
        Weights keyed by ``(equation name, term name)``.
    memory : CrankNicolsonMemory, optional
        Crank-Nicolson history of the momentum equation.
    """

    def __init__(
        self,
        scheme: IDiscretization,
        solution: ISolverProvider,
        *,
        predictor: bool,
        heat: BoussinesqConfig | None = None,
        operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
        memory: CrankNicolsonMemory | None = None,
    ) -> None:
        self.scheme = scheme
        self.solution = solution
        self.predictor = predictor
        self.heat = heat
        self.operators = {} if operators is None else operators
        self.memory = memory

    @override
    def predict(
        self,
        state: CouplingState,
        time: StepTime,
        *,
        final: bool,
        grad_mode: SolverGradMode,
    ) -> Prediction:
        buoyancy = momentum_buoyancy(
            state.fields.get(TEMPERATURE),
            self.heat,
            self.scheme,
            self.operators,
        )
        velocity, matrix, records = solve_momentum_predictor(
            state.velocity,
            state.pressure,
            state.phi,
            state.nu_eff,
            self.scheme,
            self.solution,
            final=final,
            predictor=self.predictor,
            dt=time.dt,
            r_delta_t=time.r_delta_t,
            memory=self.memory,
            operators=self.operators,
            buoyancy=buoyancy,
            grad_mode=grad_mode,
        )
        return Prediction(velocity, matrix, records)
