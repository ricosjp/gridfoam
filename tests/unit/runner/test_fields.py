"""Field construction from configured conditions and flow initialisation."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tests.helpers.cases import build_flow_case
from tests.helpers.grids import make_grid

from gridfoam.boundary.conditions.basic import DirichletBC
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.operators.flux import flux
from gridfoam.meta.config.condition import ConditionConfig
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.meta.field_names import PHI, PRESSURE, VELOCITY, field_name
from gridfoam.post.diagnostics.continuity import compute_continuity_error
from gridfoam.runner.fields import (
    create_fields,
    initial_pressure,
    initialise_flow,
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
    """Incomplete patches and invalid Dirichlet overrides are rejected."""

    def test_missing_patch_condition(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        boundary = dict(conditions["U"].boundary)
        del boundary["walls"]
        broken = _with_boundary(conditions, "U", boundary)
        with pytest.raises(ValueError, match="missing boundary conditions"):
            create_fields(grid, broken)

    def test_repeated_patch_condition(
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
    def test_invalid_dirichlet_override(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
        overrides: dict,
        message: str,
    ) -> None:
        with pytest.raises(ValueError, match=message):
            create_fields(grid, conditions, dirichlet=overrides)


class TestCreateFields:
    """Uniform fields carry configured values and unevaluated conditions."""

    def test_fields_are_named_after_conditions(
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
    def test_internal_value_is_uniform(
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

    def test_dimensions_follow_the_configuration(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        fields = create_fields(grid, conditions)
        assert fields[VELOCITY].dimension == dimVelocity
        assert fields[PRESSURE].dimension == dimKinematicPressure

    def test_conditions_are_attached_but_not_evaluated(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        field = create_fields(grid, conditions)[VELOCITY]
        assert field.boundary is not None
        assert field.boundary.values is None
        assert set(field.boundary.patches) == set(grid.patches)
        assert isinstance(field.boundary.patches[INLET], DirichletBC)

    def test_dtype_follows_the_grid(
        self, conditions: dict[str, ConditionConfig]
    ) -> None:
        grid = make_grid(dtype=torch.float32)
        field = create_fields(grid, conditions)[VELOCITY]
        assert field.data.dtype == torch.float32


class TestDirichletOverride:
    """Overrides replace fixedValue patches and keep autograd history."""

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

    def test_other_patches_and_fields_are_unchanged(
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


class TestInitialiseFlow:
    """Initial flux comes from the boundary-corrected velocity."""

    def test_flux_is_conservative_for_uniform_stream(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        fields = create_fields(grid, conditions)
        phi = initialise_flow(fields, PRESSURE)
        local, global_error = compute_continuity_error(phi, 1.0)
        assert phi.name == PHI
        assert local == pytest.approx(0.0, abs=1e-12)
        assert global_error == pytest.approx(0.0, abs=1e-12)

    def test_flux_matches_corrected_velocity(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        fields = create_fields(grid, conditions)
        phi = initialise_flow(fields, PRESSURE)
        expected = flux(fields[VELOCITY])
        torch.testing.assert_close(phi.single, expected.single)

    def test_inlet_faces_carry_uniform_inflow(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        fields = create_fields(grid, conditions)
        phi = initialise_flow(fields, PRESSURE)
        (block,) = grid.patches[INLET]
        inlet = phi.boundary_side(block.kind, block.side)
        inflow = inlet[inlet < 0.0]
        assert inflow.numel() == 4
        torch.testing.assert_close(inflow, torch.full_like(inflow, -0.25 * 0.1))

    def test_pressure_boundary_is_evaluated(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        fields = create_fields(grid, conditions)
        initialise_flow(fields, PRESSURE)
        pressure_boundary = fields[PRESSURE].boundary
        velocity_boundary = fields[VELOCITY].boundary
        assert pressure_boundary is not None
        assert velocity_boundary is not None
        assert pressure_boundary.values is not None
        assert velocity_boundary.values is not None


class TestInitialPressure:
    """Pressure boundary is evaluated against a uniform flux."""

    def test_cells_are_kept_and_boundary_evaluated(
        self,
        grid: AxisProjectedGrid,
        conditions: dict[str, ConditionConfig],
    ) -> None:
        fields = create_fields(grid, conditions)
        phi = initialise_flow(fields, PRESSURE)
        pressure = initial_pressure(fields[PRESSURE], fields[VELOCITY], phi)
        torch.testing.assert_close(pressure.data, fields[PRESSURE].data)
        updated = pressure.boundary
        assert updated is not None
        assert updated.values is not None
