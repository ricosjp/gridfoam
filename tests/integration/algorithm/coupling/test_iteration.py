"""One coupling iteration assembled with ``coupling_iteration``."""

from __future__ import annotations

from dataclasses import replace
from typing import override

import pytest
import torch
from tests.helpers.turbulence import StubTurbulence

from gridfoam.algorithm import CouplingState, StepTime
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
from gridfoam.boundary.correct import zero_gradient_field
from gridfoam.equation.context import SolvePass, SolverContext
from gridfoam.fv.operators.div import gauss_div
from gridfoam.linalg.performance import (
    ScalarPerformance,
    SolveRecord,
    SolverPerformance,
)
from gridfoam.meta.field_names import PRESSURE, VELOCITY, FieldName
from gridfoam.runner.simulation import Simulation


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


class _Marker(ICoupledStage):
    """Coupled stage that adds a uniform field and logs what it sees."""

    def __init__(self, name: str, log: list[str]) -> None:
        self.name = FieldName(name)
        self.log = log

    @override
    def archive(self, state: CouplingState, time: StepTime) -> CouplingState:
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


class TestNumerics:
    """Stages run in order, plug in, and return a consistent flow."""

    def test_uniform_slip_flow_is_unchanged_by_one_iteration(
        self, iteration: CouplingIteration, state: CouplingState
    ) -> None:
        """``U = (1, 0, 0)`` and ``p = 0`` solve the slip channel exactly.

        Every stage starts from a zero residual, so the predictor,
        pressure solve and flux correction change nothing beyond
        round-off. ``1e-12`` is far below the ``1e-8`` solver tolerance,
        so a stage that moves the exact solution fails the test.
        """
        result = iteration.run(state, StepTime.steady())
        expected = torch.zeros_like(state.velocity.data)
        expected[:, 0] = 1.0
        torch.testing.assert_close(
            result.state.velocity.data, expected, rtol=0.0, atol=1e-12
        )
        torch.testing.assert_close(
            result.state.pressure.data,
            torch.zeros_like(state.pressure.data),
            rtol=0.0,
            atol=1e-12,
        )
        torch.testing.assert_close(
            result.state.phi.pack(), state.phi.pack(), rtol=0.0, atol=1e-12
        )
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
            def apply(
                self, state: CouplingState, solve_pass: SolvePass
            ) -> StageResult:
                divergence = gauss_div(state.phi.grid, state.phi)
                seen.append(float(divergence.abs().max()))
                return StageResult(state)

        iteration.run(state, StepTime.steady(), after_pressure=_Hook())
        assert len(seen) == 1
        assert seen[0] < 1e-6

    def test_after_pressure_hook_receives_the_solve_pass(
        self, iteration: CouplingIteration, state: CouplingState
    ) -> None:
        """A final pass reaches the hook so its solves pick ``Final``."""
        seen: list[SolvePass] = []

        class _Hook(IAfterPressureCorrection):
            def apply(
                self, state: CouplingState, solve_pass: SolvePass
            ) -> StageResult:
                seen.append(solve_pass)
                return StageResult(state)

        final = SolvePass(final=True)
        iteration.run(state, StepTime.steady(), final, after_pressure=_Hook())
        assert seen == [final]

    def test_hook_records_follow_the_pressure_solve(
        self, iteration: CouplingIteration, state: CouplingState
    ) -> None:
        extra = SolveRecord(
            FieldName("s"),
            SolverPerformance.from_scalar("PCG", ScalarPerformance(1.0, 0.0)),
        )

        class _Hook(IAfterPressureCorrection):
            def apply(
                self, state: CouplingState, solve_pass: SolvePass
            ) -> StageResult:
                return StageResult(state, (extra,))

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

    def test_fields_added_by_the_hook_reach_the_result(
        self, iteration: CouplingIteration, state: CouplingState
    ) -> None:
        class _Hook(IAfterPressureCorrection):
            def apply(
                self, state: CouplingState, solve_pass: SolvePass
            ) -> StageResult:
                extra = state.pressure.with_name(FieldName("s"))
                return StageResult(state.with_fields({FieldName("s"): extra}))

        result = iteration.run(state, StepTime.steady(), after_pressure=_Hook())
        assert FieldName("s") in result.state.fields

    def test_with_turbulence_swaps_model_only(
        self,
        iteration: CouplingIteration,
    ) -> None:
        """Momentum reads the new model's ``nuEff``; other stages are kept."""
        turbulence_model = StubTurbulence()
        swapped = iteration.with_turbulence(turbulence_model)
        assert swapped.turbulence is turbulence_model
        assert swapped.pressure is iteration.pressure
        assert swapped.predictor is iteration.predictor
        assert swapped.coupled == iteration.coupled
        assert iteration.turbulence is not turbulence_model

    def test_iteration_without_turbulence_keeps_nu_eff(
        self, iteration: CouplingIteration, state: CouplingState
    ) -> None:
        """Laminar flow without a turbulence model preserves ``nu_eff``."""
        nu_eff = zero_gradient_field(
            state.nu_eff.grid,
            state.nu_eff.data,
            state.nu_eff.dimension,
            name=state.nu_eff.name,
        )
        laminar_state = replace(state, nu_eff=nu_eff)
        result = iteration.with_turbulence(None).run(
            laminar_state, StepTime.steady()
        )
        assert result.state.nu_eff is nu_eff
