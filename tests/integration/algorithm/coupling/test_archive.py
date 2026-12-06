"""Old-time archiving of the coupled stages before a transient step."""

from __future__ import annotations

from typing import override

from gridfoam.algorithm import CouplingState, StepTime
from gridfoam.algorithm.coupling.archive import OldTimeArchive
from gridfoam.algorithm.coupling.interfaces import ICoupledStage
from gridfoam.algorithm.result import StageResult
from gridfoam.equation.context import SolvePass
from gridfoam.runner.simulation import Simulation


class _Logger(ICoupledStage):
    """Coupled stage that only logs its ``archive`` calls."""

    def __init__(self, name: str, log: list[str]) -> None:
        self.name = name
        self.log = log

    @override
    def archive(self, state: CouplingState, time: StepTime) -> CouplingState:
        self.log.append(f"archive {self.name}")
        return state

    @override
    def solve(
        self,
        state: CouplingState,
        time: StepTime,
        solve_pass: SolvePass,
    ) -> StageResult:
        raise AssertionError("archiving must not solve")


class TestNumerics:
    def test_archive_calls_every_coupled_stage_in_order(
        self, case: Simulation, state: CouplingState
    ) -> None:
        log: list[str] = []
        stages = (_Logger("a", log), _Logger("b", log))
        archived = OldTimeArchive(case.scheme, stages).archive(
            state, StepTime.transient(0.1)
        )
        assert log == ["archive a", "archive b"]
        assert archived.velocity.grid is state.velocity.grid
