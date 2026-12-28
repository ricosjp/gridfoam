"""Configured scalar transport equations solved around the flow algorithm."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import final, override

from gridfoam.algorithm.interfaces import IAfterPressureCorrection
from gridfoam.algorithm.result import StageResult
from gridfoam.algorithm.state import CouplingState
from gridfoam.equation.context import SolvePass, TimeLevel
from gridfoam.equation.scalar import ScalarTransportEquation
from gridfoam.equation.weighted import WeightedEquation
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.ddt import old_time_levels
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.linalg.performance import SolveRecord, SolveRecords
from gridfoam.meta.config.user_defined_eq import (
    FieldDiffusivity,
    ScalarTransportConfig,
)
from gridfoam.meta.enums import EquationStage
from gridfoam.meta.field_names import R_DELTA_T, FieldName, field_name
from gridfoam.runner.state import SimulationState

_DEFAULT_PASS = SolvePass()


@final
class UserEquations:
    """The case's scalar transport equations, solved stage by stage.

    Each method reads a :class:`SimulationState` and returns a new one; the
    case is not touched.

    Parameters
    ----------
    specs : sequence of ScalarTransportConfig
        Configured equations, in YAML order.
    scheme : IDiscretization
        ``fvSchemes`` lookup.
    solution : ISolverProvider
        Linear solvers and relaxation factors.
    steady : bool
        SIMPLE iterations, which omit every ``ddt``.
    """

    def __init__(
        self,
        specs: Sequence[ScalarTransportConfig],
        scheme: IDiscretization,
        solution: ISolverProvider,
        *,
        steady: bool,
    ) -> None:
        self.specs = tuple(specs)
        self.scheme = scheme
        self.solution = solution
        self.steady = steady

    def unknowns(self, stage: EquationStage) -> tuple[FieldName, ...]:
        """Fields solved in ``stage``, in order.

        Parameters
        ----------
        stage : EquationStage
            Slot inside the step.

        Returns
        -------
        tuple of FieldName
            Unknowns of the stage's equations.
        """
        return tuple(
            field_name(spec.field) for spec in self.specs if spec.stage is stage
        )

    def archive(self, state: SimulationState, dt0: float) -> SimulationState:
        """Store old levels of transient scalars once per step.

        A Crank-Nicolson scalar also advances its history from the stored
        level, so the solves of the step only read it.

        Parameters
        ----------
        state : SimulationState
            State at the start of the step.
        dt0 : float
            Previous step width.

        Returns
        -------
        SimulationState
            State with archived scalars and their advanced histories.
        """
        if self.steady:
            return state
        for spec in self.specs:
            if not spec.is_transient:
                continue
            label = field_name(spec.field)
            selection = self.scheme.ddt_scheme(spec.field)
            archived = state.fields[label].store_old_time(
                dt0, levels=old_time_levels(selection.scheme)
            )
            state = replace(
                state.with_fields({label: archived}),
                history=state.history.advance(archived, selection),
            )
        return state

    def solve(
        self,
        state: SimulationState,
        stage: EquationStage,
        dt: float,
        solve_pass: SolvePass = _DEFAULT_PASS,
    ) -> tuple[SimulationState, SolveRecords]:
        """Solve the stage's scalar equations in YAML order.

        SIMPLE omits ``ddt``. Transient equations read ``rDeltaT`` when
        defined. Each equation sees the fields solved before it.

        Parameters
        ----------
        state : SimulationState
            Fields, fluxes and histories the equations read.
        stage : EquationStage
            Slot inside the step.
        dt : float
            Width of this step.
        solve_pass : SolvePass, optional
            ``Final`` solver selection and differentiation of the
            enclosing pass; the default is a non-final adjoint pass.

        Returns
        -------
        tuple of SimulationState and SolveRecords
            State with the solved scalars, and one record per equation.
        """
        records: list[SolveRecord] = []
        for spec in self.specs:
            if spec.stage is not stage:
                continue
            if self.steady:
                spec = spec.model_copy(update={"is_transient": False})
            label = field_name(spec.field)
            time = TimeLevel(
                dt if spec.is_transient else None,
                state.fields.get(R_DELTA_T),
                state.history,
            )
            result = WeightedEquation(self._equation(state, spec)).solve(
                state.fields[label], self.solution, solve_pass, time=time
            )
            state = state.with_fields({label: result.field})
            records.append(SolveRecord(result.field.name, result.performance))
        return state, tuple(records)

    def _equation(
        self, state: SimulationState, spec: ScalarTransportConfig
    ) -> ScalarTransportEquation:
        """Build one scalar equation from the current flux and diffusivity."""
        flux = (
            None if spec.flux is None else state.fluxes[field_name(spec.flux)]
        )
        diffusivity = spec.diffusivity
        gamma = (
            state.fields[field_name(diffusivity.field)]
            if isinstance(diffusivity, FieldDiffusivity)
            else diffusivity.value
        )
        return ScalarTransportEquation(self.scheme, spec, flux, gamma)


@final
@dataclass(frozen=True)
class AfterPressureEquations(IAfterPressureCorrection):
    """User equations configured to run after a pressure correction.

    Parameters
    ----------
    equations : UserEquations
        The case's scalar equations.
    base : SimulationState
        State before the flow algorithm, supplying the fields the
        coupling state does not carry.
    pressure_name : FieldName
        Solved pressure, ``p`` or ``p_rgh``.
    dt : float
        Width of this step.
    """

    equations: UserEquations
    base: SimulationState
    pressure_name: FieldName
    dt: float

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
