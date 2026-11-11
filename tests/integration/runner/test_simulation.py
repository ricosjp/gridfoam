"""Simulation.step on a prepared slip channel."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import PHI, PRESSURE, VELOCITY
from gridfoam.runner.runner import Runner

type CaseFactory = Callable[..., GridfoamConfig]


class TestNumerics:
    """One step returns a finite state and updates the case in place."""

    @pytest.mark.parametrize(
        ("options", "dt", "steady"),
        [
            pytest.param({}, 1.0, True, id="simple"),
            pytest.param(
                {"algorithm": "PISO", "end_time": 0.1, "delta_t": 0.1},
                0.1,
                False,
                id="piso",
            ),
            pytest.param(
                {"algorithm": "PIMPLE", "end_time": 0.1, "delta_t": 0.1},
                0.1,
                False,
                id="pimple",
            ),
        ],
    )
    def test_step_returns_finite_fields(
        self,
        flow_case: CaseFactory,
        options: dict[str, object],
        dt: float,
        steady: bool,
    ) -> None:
        case = Runner.from_config(flow_case(**options)).prepare()
        assert case.steady is steady
        state = case.step(1, dt, dt, dt)
        assert (state.index, state.time, state.delta_t) == (1, dt, dt)
        for tensor in (
            state.velocity.data,
            state.pressure.data,
            state.phi.single,
        ):
            assert torch.isfinite(tensor).all()
        assert state.velocity.data.shape == (case.mesh.grid.num_cells, 3)

    def test_step_stores_result_on_case(self, flow_case: CaseFactory) -> None:
        """The state's fields are the case's current fields."""
        case = Runner.from_config(flow_case()).prepare()
        state = case.step(1, 1.0, 1.0, 1.0)
        assert case.fields[VELOCITY] is state.fields[VELOCITY]
        assert case.fields[PRESSURE] is state.fields[PRESSURE]
        assert case.fluxes[PHI] is state.fluxes[PHI]

    def test_step_records_pressure_solve(self, flow_case: CaseFactory) -> None:
        case = Runner.from_config(flow_case()).prepare()
        state = case.step(1, 1.0, 1.0, 1.0)
        names = [record.name for record in state.performances]
        assert names == [VELOCITY, PRESSURE]
        assert all(
            record.performance.converged for record in state.performances
        )
