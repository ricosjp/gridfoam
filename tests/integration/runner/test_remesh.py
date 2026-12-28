"""Simulation.remesh: field transfer and rebuilt user hooks on a new grid."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from tests.helpers.cases import build_flow_case
from verifications.consistency.moving_wall.run import prepare as moving_prism

from gridfoam.algorithm import IFlowAlgorithm
from gridfoam.boundary.conditions.basic import DirichletBC
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.meta.field_names import PHI, VELOCITY
from gridfoam.runner import RemeshRequest
from gridfoam.runner.runner import Runner
from gridfoam.runner.simulation import Simulation

SHIFT = (0.1, 0.0, 0.0)


@pytest.fixture
def dynamic_config(tmp_path: Path) -> GridfoamConfig:
    """Cubic dynamic channel without an immersed body."""
    return build_flow_case(
        tmp_path, motion="dynamic", resolution=(8, 8, 8), upper=(1.0, 1.0, 1.0)
    )


@pytest.fixture
def dynamic_case(dynamic_config: GridfoamConfig) -> Simulation:
    """``dynamic_config`` prepared without user hooks."""
    return Runner.from_config(dynamic_config).prepare()


class TestNumerics:
    """A dynamic remesh rebuilds the grid and carries the flow across."""

    def test_mesh_request_builds_an_unpublished_candidate(
        self, dynamic_case: Simulation
    ) -> None:
        original = dynamic_case.mesh
        state = dynamic_case.state
        request = RemeshRequest(
            target_level=1,
            refinement_regions=(((0.0, 0.0, 0.0), (0.5, 0.5, 1.0), 1),),
            translation=SHIFT,
        )
        candidate = original.remeshed(request)
        assert candidate.grid_id == original.grid_id + 1
        assert candidate.grid.num_cells > original.grid.num_cells
        assert dynamic_case.mesh is original
        assert dynamic_case.state is state

        # An omitted setting reuses the last accepted grid, not the candidate.
        restored = dynamic_case.remesh()
        assert restored.num_cells == original.grid.num_cells
        assert dynamic_case.mesh.grid_id == 1

    def test_translation_moves_every_field_to_the_new_grid(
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

    def test_uniform_flow_is_transferred_exactly(
        self, dynamic_case: Simulation
    ) -> None:
        """Nearest-cell transfer preserves a constant exactly."""
        dynamic_case.remesh(translation=SHIFT)
        velocity = dynamic_case.fields[VELOCITY].data
        expected = torch.zeros_like(velocity)
        expected[:, 0] = 1.0
        torch.testing.assert_close(velocity, expected, rtol=0.0, atol=1e-12)
        assert torch.isfinite(dynamic_case.fluxes[PHI].single).all()

    @pytest.mark.parametrize("mode", ["update_ib", "remesh"])
    def test_pressure_correction_preserves_co_moving_flow(
        self, tmp_path: Path, mode: str
    ) -> None:
        """Only the exterior of the prism connects to the pressure outlet."""
        case = moving_prism(mode, tmp_path)
        dt = case.config.simulator.control.delta_t
        for index in range(1, 4):
            time = index * dt
            case.remesh(translation=(time, 0.0, 0.0))
            result = case.step(index, time, dt, dt)
            pressure = [
                r.performance
                for r in result.records
                if r.name == case.pressure_name
            ]
            assert pressure and all(p.converged for p in pressure)
            u = result.velocity.data
            torch.testing.assert_close(
                u,
                u.new_tensor([1.0, 0.0, 0.0]).expand_as(u),
                atol=1e-10,
                rtol=0,
            )

    def test_step_after_remesh_gives_finite_fields(
        self, dynamic_case: Simulation
    ) -> None:
        """The next step solves on the new grid with rebuilt models."""
        dynamic_case.remesh(translation=SHIFT)
        state = dynamic_case.step(1, 1.0, 1.0, 1.0)
        assert torch.isfinite(state.velocity.data).all()
        assert torch.isfinite(state.pressure.data).all()

    def test_algorithm_factory_runs_at_startup_and_again_on_the_new_grid(
        self, dynamic_config: GridfoamConfig
    ) -> None:
        """A replaced algorithm is rebuilt after a remesh, not dropped."""
        built: list[tuple[IGrid, IFlowAlgorithm]] = []

        def factory(case: Simulation) -> IFlowAlgorithm:
            assert case.algorithm is not None
            built.append((case.mesh.grid, case.algorithm))
            return case.algorithm

        case = Runner.from_config(dynamic_config).prepare(
            algorithm_factory=factory
        )
        assert [g for g, _ in built] == [case.mesh.grid]
        assert case.algorithm is built[0][1]
        grid = case.remesh(translation=SHIFT)
        assert len(built) == 2
        assert built[1][0] is grid
        assert case.algorithm is built[1][1]
        assert built[0][1] is not built[1][1]
        assert case.algorithm_factory is factory

    def test_boundary_override_is_attached_again_after_remesh(
        self, dynamic_config: GridfoamConfig
    ) -> None:
        """A condition given to ``prepare`` is attached again after remesh."""
        inlet = DirichletBC(torch.tensor([0.5, 0.0, 0.0], dtype=torch.float64))
        case = Runner.from_config(dynamic_config).prepare(
            boundary_conditions={VELOCITY: {DomainBoundaryPatch.X_MINUS: inlet}}
        )
        case.remesh(translation=SHIFT)
        boundary = case.fields[VELOCITY].boundary
        assert boundary is not None
        assert boundary.patches[DomainBoundaryPatch.X_MINUS] is inlet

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
    """Remesh requests that the mesh cannot honor."""

    def test_remesh_of_static_mesh_is_rejected(self, tmp_path: Path) -> None:
        case = Runner.from_config(build_flow_case(tmp_path)).prepare()
        with pytest.raises(ValueError, match="dynamic"):
            case.remesh(translation=SHIFT)

    @pytest.mark.parametrize(
        "rotation",
        [
            pytest.param({"rotation_axis": (0.0, 0.0, 1.0)}, id="axis-only"),
            pytest.param({"rotation_angle": 0.1}, id="angle-only"),
        ],
    )
    def test_rotation_without_axis_and_angle_is_rejected(
        self, dynamic_case: Simulation, rotation: dict[str, Any]
    ) -> None:
        with pytest.raises(ValueError, match="axis and an angle"):
            dynamic_case.remesh(**rotation)
        assert dynamic_case.mesh.grid_id == 0

    def test_per_face_boundary_keeps_published_case(
        self, dynamic_config: GridfoamConfig
    ) -> None:
        inlet = DirichletBC(torch.ones((8, 3), dtype=torch.float64))
        case = Runner.from_config(dynamic_config).prepare(
            boundary_conditions={VELOCITY: {DomainBoundaryPatch.X_MINUS: inlet}}
        )
        old = case.mesh.grid
        with pytest.raises(ValueError, match="per-face"):
            case.remesh(
                target_level=1,
                refinement_regions=[((0.0, 0.0, 0.0), (0.5, 0.5, 1.0), 1)],
            )
        assert case.mesh.grid is old
        assert old.num_cells == 64
        assert case.mesh.grid_id == 0
        assert case.fields[VELOCITY].grid is old
        assert case.fluxes[PHI].grid is old

    def test_rejected_candidate_does_not_change_settings_or_fields(
        self, dynamic_config: GridfoamConfig
    ) -> None:
        candidates: list[int] = []

        def factory(trial: Simulation) -> IFlowAlgorithm:
            assert trial.algorithm is not None
            candidates.append(trial.mesh.grid.num_cells)
            if len(candidates) == 2:
                raise RuntimeError("reject rebuilt algorithm")
            return trial.algorithm

        case = Runner.from_config(dynamic_config).prepare(
            algorithm_factory=factory
        )
        old, state = case.mesh, case.state
        with pytest.raises(RuntimeError, match="reject rebuilt"):
            case.remesh(
                target_level=1,
                translation=SHIFT,
                refinement_regions=[((0.0, 0.0, 0.0), (0.5, 0.5, 1.0), 1)],
            )
        assert candidates == [64, 112]
        assert case.mesh is old and old.grid_id == 0
        assert case.state is state
        assert case.step(1, 1.0, 1.0, 1.0).velocity.grid is old.grid
        new = case.remesh()
        assert candidates == [64, 112, 64]
        assert case.mesh.grid_id == 1
        assert case.initial_residuals is None
        assert old.grid_id == 0
        assert new is not old.grid
        assert all(field.grid is new for field in case.fields.values())
        assert all(flux.grid is new for flux in case.fluxes.values())
