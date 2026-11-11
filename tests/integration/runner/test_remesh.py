"""Remeshing a static and a dynamic case."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch

from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import PHI, VELOCITY
from gridfoam.runner.runner import Runner
from gridfoam.runner.simulation import Simulation

type CaseFactory = Callable[..., GridfoamConfig]

SHIFT = (0.1, 0.0, 0.0)


@pytest.fixture
def dynamic_case(flow_case: CaseFactory) -> Simulation:
    """Cubic dynamic channel without an immersed body."""
    config = flow_case(
        motion="dynamic", resolution=(8, 8, 8), upper=(1.0, 1.0, 1.0)
    )
    return Runner.from_config(config).prepare()


class TestNumerics:
    """A dynamic remesh rebuilds the grid and carries the flow across."""

    def test_translation_publishes_new_grid(
        self, dynamic_case: Simulation
    ) -> None:
        old = dynamic_case.mesh.grid
        grid = dynamic_case.remesh(translation=SHIFT)
        assert dynamic_case.mesh.grid_id == 1
        assert grid is dynamic_case.mesh.grid
        assert grid is not old
        for field in dynamic_case.fields.values():
            assert field.grid is grid
        assert dynamic_case.fluxes[PHI].grid is grid

    def test_uniform_flow_survives_transfer(
        self, dynamic_case: Simulation
    ) -> None:
        """Nearest-cell transfer preserves a constant exactly."""
        dynamic_case.remesh(translation=SHIFT)
        velocity = dynamic_case.fields[VELOCITY].data
        expected = torch.zeros_like(velocity)
        expected[:, 0] = 1.0
        torch.testing.assert_close(velocity, expected, rtol=0.0, atol=1e-12)
        assert torch.isfinite(dynamic_case.fluxes[PHI].single).all()

    def test_step_after_remesh(self, dynamic_case: Simulation) -> None:
        """The next step solves on the new grid with rebuilt models."""
        dynamic_case.remesh(translation=SHIFT)
        state = dynamic_case.step(1, 1.0, 1.0, 1.0)
        assert torch.isfinite(state.velocity.data).all()
        assert torch.isfinite(state.pressure.data).all()

    def test_before_step_hook_remeshes_in_run(
        self, dynamic_case: Simulation
    ) -> None:
        """``before_step`` receives the upcoming index and may remesh."""
        runner = Runner(dynamic_case.config)
        calls: list[tuple[int, float]] = []

        def hook(case: Simulation, index: int, time: float) -> None:
            calls.append((index, time))
            case.remesh(translation=SHIFT)

        steps = list(runner.iterate(dynamic_case, before_step=hook))
        assert calls == [(1, 0.0)]
        assert len(steps) == 1
        assert dynamic_case.mesh.grid_id == 1


class TestErrorHandling:
    """Remesh requests that the mesh cannot honour."""

    def test_static_mesh_cannot_remesh(self, flow_case: CaseFactory) -> None:
        case = Runner.from_config(flow_case()).prepare()
        with pytest.raises(ValueError, match="dynamic"):
            case.remesh(translation=SHIFT)

    @pytest.mark.parametrize(
        "rotation",
        [
            pytest.param({"rotation_axis": (0.0, 0.0, 1.0)}, id="axis-only"),
            pytest.param({"rotation_angle": 0.1}, id="angle-only"),
        ],
    )
    def test_rotation_needs_axis_and_angle(
        self, dynamic_case: Simulation, rotation: dict[str, Any]
    ) -> None:
        with pytest.raises(ValueError, match="axis and an angle"):
            dynamic_case.remesh(**rotation)
        assert dynamic_case.mesh.grid_id == 0
