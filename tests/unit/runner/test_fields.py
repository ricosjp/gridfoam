"""Field construction, boundary overrides and flow initialization."""

from __future__ import annotations

from pathlib import Path

import fluxel
import pytest
import torch
from tests.helpers.cases import build_flow_case
from tests.helpers.grids import make_grid

from gridfoam.boundary.conditions.basic import DirichletBC, ZeroGradientBC
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.operators.flux import flux
from gridfoam.meta.config.condition import ConditionConfig
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.meta.field_names import PHI, PRESSURE, VELOCITY, field_name
from gridfoam.post.diagnostics.continuity import compute_continuity_error
from gridfoam.runner.fields import (
    create_fields,
    initial_pressure,
    initialize_flow,
    override_boundaries,
)
from gridfoam.utils.dimensions import dimKinematicPressure, dimVelocity

INLET = DomainBoundaryPatch.X_MINUS
OUTLET = DomainBoundaryPatch.X_PLUS


@pytest.fixture
def grid() -> AxisProjectedGrid:
    return make_grid()


@pytest.fixture
def conditions(tmp_path: Path) -> dict[str, ConditionConfig]:
    return dict(build_flow_case(tmp_path).simulator.conditions)


def _with_boundary(
    conditions: dict[str, ConditionConfig], name: str, boundary: dict
) -> dict[str, ConditionConfig]:
    updated = dict(conditions)
    updated[name] = conditions[name].model_copy(update={"boundary": boundary})
    return updated


class TestErrorHandling:
    """Incomplete patches and invalid Dirichlet or boundary overrides fail."""

    def test_missing_patch_condition_is_rejected(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        boundary = dict(conditions["U"].boundary)
        del boundary["walls"]
        broken = _with_boundary(conditions, "U", boundary)
        with pytest.raises(ValueError, match="missing boundary conditions"):
            create_fields(grid, broken)

    def test_repeated_patch_condition_is_rejected(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        boundary = dict(conditions["p"].boundary)
        boundary["again"] = boundary["inlet"]
        broken = _with_boundary(conditions, "p", boundary)
        with pytest.raises(ValueError, match="repeated boundary"):
            create_fields(grid, broken)

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            (
                {field_name("T"): {INLET: torch.zeros(())}},
                "unknown Dirichlet fields",
            ),
            (
                {VELOCITY: {"nowhere": torch.zeros(3)}},
                "unknown boundary patch",
            ),
            (
                {VELOCITY: {OUTLET: torch.zeros(3)}},
                "requires a fixedValue",
            ),
            (
                {VELOCITY: {INLET: torch.ones(3, dtype=torch.int64)}},
                "finite floating",
            ),
            (
                {VELOCITY: {INLET: torch.tensor([1.0, float("nan"), 0.0])}},
                "finite floating",
            ),
            (
                {VELOCITY: {INLET: torch.tensor([1.0, float("inf"), 0.0])}},
                "finite floating",
            ),
            ({VELOCITY: {INLET: torch.zeros(2)}}, "does not match"),
            ({VELOCITY: {INLET: torch.zeros(7, 3)}}, "does not match"),
        ],
        ids=[
            "unknown-field",
            "unknown-patch",
            "not-fixed-value",
            "integer",
            "nan",
            "inf",
            "wrong-components",
            "wrong-face-count",
        ],
    )
    def test_invalid_dirichlet_override_is_rejected(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
        overrides: dict,
        message: str,
    ) -> None:
        with pytest.raises(ValueError, match=message):
            create_fields(grid, conditions, dirichlet=overrides)

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            pytest.param(
                {field_name("T"): {INLET: ZeroGradientBC()}},
                "unknown field T",
                id="unknown-field",
            ),
            pytest.param(
                {VELOCITY: {"nowhere": ZeroGradientBC()}},
                "unknown patches",
                id="unknown-patch",
            ),
        ],
    )
    def test_boundary_override_of_unknown_target_is_rejected(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
        overrides: dict,
        message: str,
    ) -> None:
        fields = create_fields(grid, conditions)
        with pytest.raises(ValueError, match=message):
            override_boundaries(fields, overrides)

    def test_boundary_override_value_of_another_grid_is_rejected(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        """A per-face value of another grid is rejected, not mis-indexed."""
        fields = create_fields(grid, conditions)
        inlet = DirichletBC(torch.zeros(1000, 3, dtype=grid.dtype))
        with pytest.raises(ValueError, match="does not match") as info:
            override_boundaries(fields, {VELOCITY: {INLET: inlet}})
        assert "LocalBoundaryCondition" in "".join(info.value.__notes__)


class TestNumerics:
    """Fields carry configured values; initial flux and pressure follow."""

    def test_patches_without_faces_need_no_condition(
        self, conditions: dict[str, ConditionConfig]
    ) -> None:
        """The two sides of a periodic axis have no faces to condition."""
        manager = fluxel.FluxelManager(
            fluxel.BoundingBox((0.0, 0.0, 0.0), (1.0, 1.0, 0.1)),
            (4, 4, 1),
            0,
            periodic=(True, False, False),
        )
        grid = AxisProjectedGrid.create(
            manager.build_axis_projected_mesh(None, 0, []),
            dtype=torch.float64,
            device=torch.device("cpu"),
        ).with_empty_patches(
            (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS)
        )
        seams = {DomainBoundaryPatch.X_MINUS, DomainBoundaryPatch.X_PLUS}
        assert all(
            side.num_faces == 0 for name in seams for side in grid.patches[name]
        )
        trimmed = {
            name: _with_boundary(
                conditions,
                name,
                {
                    key: value.model_copy(
                        update={
                            "patches": [
                                patch
                                for patch in value.patches
                                if patch not in seams
                            ]
                        }
                    )
                    for key, value in config.boundary.items()
                    if any(patch not in seams for patch in value.patches)
                },
            )[name]
            for name, config in conditions.items()
        }
        fields = create_fields(grid, trimmed)
        assert set(fields[VELOCITY].boundary.patches) >= seams  # type: ignore[union-attr]

    def test_created_fields_are_named_after_conditions(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        fields = create_fields(grid, conditions)
        assert set(fields) == {VELOCITY, PRESSURE}
        assert all(fields[name].name == name for name in fields)

    @pytest.mark.parametrize(
        ("name", "value", "shape"),
        [("U", [1.0, 0.0, 0.0], (3,)), ("p", 0.0, ())],
    )
    def test_created_internal_value_is_uniform(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
        name: str,
        value: object,
        shape: tuple[int, ...],
    ) -> None:
        field = create_fields(grid, conditions)[field_name(name)]
        expected = torch.broadcast_to(
            torch.tensor(value, dtype=grid.dtype), (grid.num_cells, *shape)
        )
        torch.testing.assert_close(field.data, expected)

    def test_created_dimensions_follow_the_configuration(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        fields = create_fields(grid, conditions)
        assert fields[VELOCITY].dimension == dimVelocity
        assert fields[PRESSURE].dimension == dimKinematicPressure

    def test_created_conditions_are_attached_but_not_evaluated(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        field = create_fields(grid, conditions)[VELOCITY]
        assert field.boundary is not None
        assert field.boundary.values is None
        assert set(field.boundary.patches) == set(grid.patches)
        assert isinstance(field.boundary.patches[INLET], DirichletBC)

    def test_created_dtype_follows_the_grid(
        self, conditions: dict[str, ConditionConfig]
    ) -> None:
        grid = make_grid(dtype=torch.float32)
        field = create_fields(grid, conditions)[VELOCITY]
        assert field.data.dtype == torch.float32

    @pytest.mark.parametrize(
        "shape", [(3,), (4, 3)], ids=["uniform", "per-face"]
    )
    def test_override_replaces_patch_value(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
        shape: tuple[int, ...],
    ) -> None:
        value = torch.full(shape, 2.0, dtype=grid.dtype)
        fields = create_fields(
            grid, conditions, dirichlet={VELOCITY: {INLET: value}}
        )
        boundary = fields[VELOCITY].boundary
        assert boundary is not None
        patch = boundary.patches[INLET]
        assert isinstance(patch, DirichletBC)
        torch.testing.assert_close(patch.value, value)

    def test_override_leaves_other_patches_and_fields_unchanged(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        baseline = create_fields(grid, conditions)
        value = torch.full((3,), 2.0, dtype=grid.dtype)
        fields = create_fields(
            grid, conditions, dirichlet={VELOCITY: {INLET: value}}
        )
        pressure = fields[PRESSURE].boundary
        baseline_pressure = baseline[PRESSURE].boundary
        velocity = fields[VELOCITY].boundary
        baseline_velocity = baseline[VELOCITY].boundary
        assert pressure is not None
        assert baseline_pressure is not None
        assert velocity is not None
        assert baseline_velocity is not None
        assert pressure.patches.keys() == baseline_pressure.patches.keys()
        assert type(velocity.patches[OUTLET]) is type(
            baseline_velocity.patches[OUTLET]
        )

    def test_gradient_flows_through_override(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        value = torch.tensor([1.0, 0.0, 0.0], dtype=grid.dtype)
        value.requires_grad_()
        fields = create_fields(
            grid, conditions, dirichlet={VELOCITY: {INLET: value}}
        )
        boundary = fields[VELOCITY].boundary
        assert boundary is not None
        patch = boundary.patches[INLET]
        assert isinstance(patch, DirichletBC)
        patch.value.sum().backward()
        assert value.grad is not None

    def test_initial_flux_is_conservative_for_uniform_stream(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        fields, phi = initialize_flow(create_fields(grid, conditions), PRESSURE)
        local, global_error = compute_continuity_error(phi, 1.0)
        assert phi.name == PHI
        assert local == pytest.approx(0.0, abs=1e-12)
        assert global_error == pytest.approx(0.0, abs=1e-12)

    def test_initial_flux_matches_corrected_velocity(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        fields, phi = initialize_flow(create_fields(grid, conditions), PRESSURE)
        expected = flux(fields[VELOCITY])
        torch.testing.assert_close(phi.single, expected.single)

    def test_initial_flux_inlet_faces_carry_uniform_inflow(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        fields, phi = initialize_flow(create_fields(grid, conditions), PRESSURE)
        (block,) = grid.patches[INLET]
        inlet = phi.boundary_side(block.kind, block.side)
        inflow = inlet[inlet < 0.0]
        assert inflow.numel() == 4
        torch.testing.assert_close(inflow, torch.full_like(inflow, -0.25 * 0.1))

    def test_initialize_flow_evaluates_pressure_boundary(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        start = create_fields(grid, conditions)
        fields, _ = initialize_flow(start, PRESSURE)
        assert fields is not start
        pressure_boundary = fields[PRESSURE].boundary
        velocity_boundary = fields[VELOCITY].boundary
        assert pressure_boundary is not None
        assert velocity_boundary is not None
        assert pressure_boundary.values is not None
        assert velocity_boundary.values is not None

    def test_initial_pressure_keeps_cells_and_evaluates_boundary(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        fields, phi = initialize_flow(create_fields(grid, conditions), PRESSURE)
        pressure = initial_pressure(fields[PRESSURE], fields[VELOCITY], phi)
        torch.testing.assert_close(pressure.data, fields[PRESSURE].data)
        updated = pressure.boundary
        assert updated is not None
        assert updated.values is not None
