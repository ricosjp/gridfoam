"""One numerical step shared by regular and differentiable runs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import final, override

from gridfoam.algorithm.interfaces import (
    IAfterPressureCorrection,
    IFlowAlgorithm,
)
from gridfoam.algorithm.result import StageResult
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.core.fields import CellField
from gridfoam.equation.context import SolvePass
from gridfoam.linalg.performance import SolveRecords
from gridfoam.meta.enums import EquationStage
from gridfoam.meta.field_names import PRESSURE, R_DELTA_T, FieldName
from gridfoam.runner._equations import UserEquations
from gridfoam.runner.state import CaseState

type Viscosity = Callable[[Mapping[FieldName, CellField], CellField], CellField]


@final
class _AfterPressureEquations(IAfterPressureCorrection):
    """User equations configured to run after a pressure correction.

    Parameters
    ----------
    equations : UserEquations
        The case's scalar equations.
    base : CaseState
        State before the flow algorithm, supplying the fields the
        coupling state does not carry.
    pressure_name : FieldName
        Solved pressure, ``p`` or ``p_rgh``.
    dt : float
        Width of this step.
    """

    def __init__(
        self,
        equations: UserEquations,
        base: CaseState,
        pressure_name: FieldName,
        dt: float,
    ) -> None:
        self.equations = equations
        self.base = base
        self.pressure_name = pressure_name
        self.dt = dt

    @override
    def apply(self, state: CouplingState, solve_pass: SolvePass) -> StageResult:
        """Solve the equations on the corrected flow and return them."""
        view = self.base.with_coupling(state, self.pressure_name)
        stage = EquationStage.AFTER_PRESSURE
        solved, records = self.equations.solve(view, stage, self.dt, solve_pass)
        unknowns = self.equations.unknowns(stage)
        return StageResult(
            state.with_fields({name: solved.fields[name] for name in unknowns}),
            records,
        )


def advance(
    state: CaseState,
    algorithm: IFlowAlgorithm | None,
    time: StepTime,
    *,
    equations: UserEquations | None = None,
    pressure_name: FieldName = PRESSURE,
    viscosity: Viscosity | None = None,
) -> tuple[CaseState, SolveRecords]:
    """Advance once without publishing the result or testing convergence.

    Parameters
    ----------
    state : CaseState
        Fields and histories at the start of this step.
    algorithm : IFlowAlgorithm or None
        Flow driver, omitted for equations-only cases.
    time : StepTime
        Widths for the driver and scalar history. Configured scalar
        stages receive both case widths, even for a steady case.
    equations : UserEquations, optional
        Configured scalar stages, absent for a flow-only evaluation.
    pressure_name : FieldName, optional
        Solved pressure field.
    viscosity : callable, optional
        Recompute molecular viscosity after the before-momentum equations.
        A fixed-coefficient evaluation keeps its supplied viscosity.

    Returns
    -------
    CaseState, SolveRecords
        Next state and all solve records in execution order.
    """
    records: SolveRecords = ()
    hook = None
    if equations is not None:
        dt, dt0 = time.require_transient()
        state = equations.archive(state, dt0)
        state, records = equations.solve(
            state, EquationStage.BEFORE_MOMENTUM, dt
        )
        if algorithm is None:
            state, solved = equations.solve(
                state, EquationStage.AFTER_PRESSURE, dt
            )
            records += solved
        else:
            hook = _AfterPressureEquations(equations, state, pressure_name, dt)

    if algorithm is not None:
        model = state.turbulence_state
        if model is None:
            raise ValueError("flow step requires a viscosity state")
        if viscosity is not None:
            nu = viscosity(state.fields, model.nu)
            model = replace(model, nu=nu, nu_eff=None)
        result = algorithm.step(
            state.coupling(pressure_name, model),
            replace(
                time, r_delta_t=state.fields.get(R_DELTA_T, time.r_delta_t)
            ),
            after_pressure=hook,
        )
        state = state.with_coupling(result.state, pressure_name)
        records += result.records

    if equations is not None:
        assert time.dt is not None
        state, solved = equations.solve(
            state, EquationStage.AFTER_TURBULENCE, time.dt
        )
        records += solved
    return state, records
