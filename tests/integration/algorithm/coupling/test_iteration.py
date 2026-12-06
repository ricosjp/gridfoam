"""One coupling iteration assembled with ``coupling_iteration``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import override

import pytest
import torch

from gridfoam.algorithm import CouplingState, StepTime
from gridfoam.algorithm.coupling.archive import OldTimeArchive
from gridfoam.algorithm.coupling.corrector import (
    PressureCorrector,
    PressureOptions,
)
from gridfoam.algorithm.coupling.interfaces import ICoupledStage
from gridfoam.algorithm.coupling.iteration import (
    CouplingIteration,
    coupling_iteration,
    make_turbulence_model,
)
from gridfoam.algorithm.interfaces import IAfterPressureCorrection
from gridfoam.algorithm.result import StageResult
from gridfoam.equation.context import SolvePass, SolverContext
from gridfoam.fv.operators.div import gauss_div
from gridfoam.linalg.performance import (
    ScalarPerformance,
    SolveRecord,
    SolverPerformance,
)
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import PHI, PRESSURE, VELOCITY, FieldName
from gridfoam.runner.runner import Runner
from gridfoam.runner.simulation import Simulation

type CaseFactory = Callable[..., GridfoamConfig]


@pytest.fixture
def case(flow_case: CaseFactory) -> Simulation:
    """Prepared SIMPLE slip channel."""
    return Runner.from_config(flow_case()).prepare()


@pytest.fixture
def iteration(case: Simulation) -> CouplingIteration:
    """Default stages around a relaxed SIMPLE pressure corrector."""
    simple = case.config.simulator.fv_solution.SIMPLE
    assert simple is not None
    pressure = PressureCorrector(
        SolverContext(case.scheme, case.solution),
        simple,
        PressureOptions(relax_pressure=True),
    )
    context = SolverContext(case.scheme, case.solution)
    turbulence = make_turbulence_model(
        context, case.config.simulator.flow_properties.turbulence
    )
    return coupling_iteration(
        context,
        pressure,
        momentum_predictor=True,
        turbulence=turbulence,
    )


@pytest.fixture
def state(case: Simulation) -> CouplingState:
    """Flow at the start of the first iteration."""
    assert case.state.turbulence_state is not None
    nu = case.molecular_viscosity(case.fields, case.state.turbulence_state.nu)
    turbulence = replace(case.state.turbulence_state, nu=nu, nu_eff=None)
    return CouplingState(
        case.fields[VELOCITY],
        case.fields[PRESSURE],
        case.fluxes[PHI],
        nu,
        turbulence_state=turbulence,
    )


class _Marker(ICoupledStage):
    """Coupled stage that adds a uniform field and logs its calls."""

    def __init__(self, name: str, log: list[str]) -> None:
        self.name = FieldName(name)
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
        self.log.append(f"solve {self.name} sees {sorted(state.fields)}")
        marker = state.pressure.with_data(
            torch.ones_like(state.pressure.data)
        ).with_name(self.name)
        return StageResult(state.with_fields({self.name: marker}))


class TestErrorHandling:
    """Writes to the read-only state are rejected."""

    def test_coupling_state_named_fields_are_read_only(
        self, state: CouplingState
    ) -> None:
        with pytest.raises(TypeError):
            state.fields[FieldName("x")] = state.pressure  # type: ignore[index]
        with pytest.raises(TypeError):
            state.fluxes[FieldName("x")] = state.phi  # type: ignore[index]


class TestNumerics:
    """Stages run in order, plug in, and return a consistent flow."""

    def test_iteration_returns_finite_flow(
        self, iteration: CouplingIteration, state: CouplingState
    ) -> None:
        result = iteration.run(state, StepTime.steady())
        assert torch.isfinite(result.state.velocity.data).all()
        assert torch.isfinite(result.state.pressure.data).all()
        assert torch.isfinite(result.state.phi.single).all()
        assert result.state.velocity.grid is state.velocity.grid

    def test_records_follow_stage_order(
        self, iteration: CouplingIteration, state: CouplingState
    ) -> None:
        """Predictor first, then the pressure solve of the corrector."""
        result = iteration.run(state, StepTime.steady())
        assert [record.name for record in result.records] == [
            VELOCITY,
            PRESSURE,
        ]

    def test_without_momentum_predictor_only_pressure_is_solved(
        self, case: Simulation, state: CouplingState
    ) -> None:
        simple = case.config.simulator.fv_solution.SIMPLE
        assert simple is not None
        context = SolverContext(case.scheme, case.solution)
        pressure = PressureCorrector(
            context, simple, PressureOptions(relax_pressure=True)
        )
        turbulence = make_turbulence_model(
            context, case.config.simulator.flow_properties.turbulence
        )
        iteration = coupling_iteration(
            context,
            pressure,
            momentum_predictor=False,
            turbulence=turbulence,
        )
        result = iteration.run(state, StepTime.steady())
        assert [record.name for record in result.records] == [PRESSURE]
        assert torch.isfinite(result.state.velocity.data).all()

    def test_after_pressure_hook_sees_corrected_flux(
        self, iteration: CouplingIteration, state: CouplingState
    ) -> None:
        """The hook runs once, on the flux that satisfies continuity."""
        seen: list[float] = []

        class _Hook(IAfterPressureCorrection):
            def __call__(self, corrected: CouplingState) -> StageResult:
                divergence = gauss_div(corrected.phi.grid, corrected.phi)
                seen.append(float(divergence.abs().max()))
                return StageResult(corrected)

        iteration.run(state, StepTime.steady(), after_pressure=_Hook())
        assert len(seen) == 1
        assert seen[0] < 1e-6

    def test_hook_records_follow_the_pressure_solve(
        self, iteration: CouplingIteration, state: CouplingState
    ) -> None:
        extra = SolveRecord(
            FieldName("s"),
            SolverPerformance.from_scalar("PCG", ScalarPerformance(1.0, 0.0)),
        )

        class _Hook(IAfterPressureCorrection):
            def __call__(self, corrected: CouplingState) -> StageResult:
                return StageResult(corrected, (extra,))

        result = iteration.run(state, StepTime.steady(), after_pressure=_Hook())
        assert [record.name for record in result.records] == [
            VELOCITY,
            PRESSURE,
            FieldName("s"),
        ]

    def test_coupled_stages_run_in_order_and_hand_on_their_fields(
        self, iteration: CouplingIteration, state: CouplingState
    ) -> None:
        log: list[str] = []
        stages = (_Marker("a", log), _Marker("b", log))
        result = replace(iteration, coupled=stages).run(
            state, StepTime.steady()
        )
        assert log == ["solve a sees []", "solve b sees ['a']"]
        assert {"a", "b"} <= set(result.state.fields)

    def test_archive_calls_every_coupled_stage_in_order(
        self, case: Simulation, state: CouplingState
    ) -> None:
        log: list[str] = []
        stages = (_Marker("a", log), _Marker("b", log))
        archive = OldTimeArchive(case.scheme, stages)
        archived = archive.archive(state, StepTime.transient(0.1))
        assert log == ["archive a", "archive b"]
        assert archived.velocity.grid is state.velocity.grid

    def test_after_pressure_hook_may_return_the_fields_it_solved(
        self, iteration: CouplingIteration, state: CouplingState
    ) -> None:
        class _Hook(IAfterPressureCorrection):
            def __call__(self, corrected: CouplingState) -> StageResult:
                extra = corrected.pressure.with_name(FieldName("s"))
                return StageResult(
                    corrected.with_fields({FieldName("s"): extra})
                )

        result = iteration.run(state, StepTime.steady(), after_pressure=_Hook())
        assert FieldName("s") in result.state.fields
