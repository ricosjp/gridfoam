"""One coupling iteration assembled with ``coupling_iteration``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pytest
import torch

from gridfoam.algorithm import CouplingState, StepTime
from gridfoam.algorithm.coupling.corrector import PressureCorrector
from gridfoam.algorithm.coupling.iteration import (
    CouplingIteration,
    coupling_iteration,
)
from gridfoam.algorithm.interfaces import IAfterPressureCorrection
from gridfoam.algorithm.result import SolveRecord
from gridfoam.fv.operators.div import gauss_div
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import PHI, PRESSURE, VELOCITY
from gridfoam.physics.turbulence.transport.factory import make_turbulence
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
        case.scheme,
        case.solution,
        simple,
        n_correctors=1,
        relax_pressure=True,
        ddt_corr=False,
        consistent=False,
        floor_consistent=False,
    )
    turbulence = make_turbulence(
        case.config.simulator.flow_properties.turbulence,
        case.scheme,
        case.solution,
    )
    return coupling_iteration(
        case.scheme,
        case.solution,
        pressure,
        predictor=True,
        turbulence=turbulence,
    )


@pytest.fixture
def state(case: Simulation) -> CouplingState:
    """Flow at the start of the first iteration."""
    assert case.turbulence_state is not None
    nu = case.molecular_viscosity(case.turbulence_state.nu)
    turbulence = replace(case.turbulence_state, nu=nu, nu_eff=None)
    return CouplingState(
        case.fields[VELOCITY],
        case.fields[PRESSURE],
        case.fluxes[PHI],
        nu,
        turbulence_state=turbulence,
    )


class TestNumerics:
    """Stages run in order and return a consistent flow."""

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

    def test_after_pressure_hook_sees_corrected_flux(
        self, iteration: CouplingIteration, state: CouplingState
    ) -> None:
        """The hook runs once, on the flux that satisfies continuity."""
        seen: list[float] = []

        class _Hook(IAfterPressureCorrection):
            def __call__(
                self, corrected: CouplingState, records: list[SolveRecord]
            ) -> None:
                divergence = gauss_div(corrected.phi.grid, corrected.phi)
                seen.append(float(divergence.abs().max()))

        iteration.run(state, StepTime.steady(), after_pressure=_Hook())
        assert len(seen) == 1
        assert seen[0] < 1e-6
