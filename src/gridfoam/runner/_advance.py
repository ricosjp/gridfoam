"""One numerical step shared by regular and differentiable runs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from gridfoam.algorithm.interfaces import (
    IAfterPressureCorrection,
    IFlowAlgorithm,
)
from gridfoam.algorithm.state import StepTime
from gridfoam.core.fields import CellField
from gridfoam.linalg.performance import SolveRecords
from gridfoam.meta.enums import EquationStage
from gridfoam.meta.field_names import PRESSURE, R_DELTA_T, FieldName
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.runner._equations import AfterPressureEquations, UserEquations
from gridfoam.runner.state import SimulationState

type UpdateTransport = Callable[
    [Mapping[FieldName, CellField], TurbulenceState], TurbulenceState
]


@dataclass(frozen=True)
class AdvanceResult:
    """State and solve records before the runner checks convergence."""

    state: SimulationState
    records: SolveRecords


@dataclass(frozen=True)
class CaseAdvance:
    """Schedule the case equations around an optional flow step."""

    equations: UserEquations
    flow: FlowAdvance | None

    def advance(self, state: SimulationState, time: StepTime) -> AdvanceResult:
        """Archive once and collect the scalar and flow records in order."""
        dt, dt0 = time.require_transient()
        state = self.equations.archive(state, dt0)
        state, before = self.equations.solve(
            state, EquationStage.BEFORE_MOMENTUM, dt
        )
        if self.flow is None:
            state, middle = self.equations.solve(
                state, EquationStage.AFTER_PRESSURE, dt
            )
        else:
            hook = AfterPressureEquations(
                self.equations, state, self.flow.pressure_name, dt
            )
            result = self.flow.advance(state, time, after_pressure=hook)
            state, middle = result.state, result.records
        state, after = self.equations.solve(
            state, EquationStage.AFTER_TURBULENCE, dt
        )
        return AdvanceResult(state, before + middle + after)


@dataclass(frozen=True)
class FlowAdvance:
    """Run the same coupling step for a case or differentiable evaluation.

    A case supplies the transport law evaluated after the scalar equations.
    A parameterized solve retains the viscosity bound to its initial state.
    """

    algorithm: IFlowAlgorithm
    pressure_name: FieldName = PRESSURE
    update_transport: UpdateTransport | None = None

    def advance(
        self,
        state: SimulationState,
        time: StepTime,
        *,
        after_pressure: IAfterPressureCorrection | None = None,
    ) -> AdvanceResult:
        """Convert to coupling fields and return the updated case state."""
        model = state.turbulence_state
        if model is None:
            raise ValueError("flow step requires a viscosity state")
        if self.update_transport is not None:
            model = self.update_transport(state.fields, model)
        result = self.algorithm.step(
            state.coupling(self.pressure_name, model),
            replace(
                time, r_delta_t=state.fields.get(R_DELTA_T, time.r_delta_t)
            ),
            after_pressure=after_pressure,
        )
        return AdvanceResult(
            state.with_coupling(result.state, self.pressure_name),
            result.records,
        )
