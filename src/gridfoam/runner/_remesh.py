"""Validate motion and transfer fields without owning a running case."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import fluxel

from gridfoam.boundary.conditions.basic import DirichletBC
from gridfoam.core.fields import CellField, transfer_cell_fields
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.equation.context import TimeHistory
from gridfoam.meta.config.base import Float3
from gridfoam.meta.config.condition import ConditionConfig
from gridfoam.meta.field_names import FieldName
from gridfoam.runner.fields import (
    BoundaryOverrides,
    create_fields,
    override_boundaries,
)
from gridfoam.runner.state import SimulationState


def resolve_rotation(
    axis: fluxel.Axis | Float3 | None,
    angle: float | None,
    quaternion: Sequence[float] | None,
    *,
    degrees: bool,
) -> tuple[float, ...] | None:
    """Normalize rotation arguments once at the case boundary."""
    if quaternion is not None:
        return tuple(quaternion)
    if axis is None and angle is None:
        return None
    if axis is None or angle is None:
        raise ValueError("rotation requires both an axis and an angle")
    return tuple(
        fluxel.quaternion_from_axis_angle(axis, angle, degrees=degrees)
    )


def check_remesh_inputs(fields: Mapping[FieldName, CellField]) -> None:
    """Reject fixed arrays tied to the old face order before calling Fluxel."""
    for name, field in fields.items():
        if field.boundary is None:
            continue
        for patch, condition in field.boundary.patches.items():
            if isinstance(condition, DirichletBC) and (
                tuple(condition.value.shape) != field.component_shape
            ):
                raise ValueError(
                    f"cannot remesh {name}.{patch} with per-face fixed values; "
                    "compute values from the patch in a LocalBoundaryCondition"
                )


def transfer_state(
    state: SimulationState,
    grid: IGrid,
    conditions: dict[str, ConditionConfig],
    overrides: BoundaryOverrides,
) -> SimulationState:
    """Transfer cell values, rebind patches and restart time histories.

    Nearest-cell sampling preserves constants and bounds. The initializer
    rebuilds fluxes and models on the new grid after this transfer.
    """
    templates = override_boundaries(create_fields(grid, conditions), overrides)
    boundaries = {
        name: value.boundary.patches
        for name, value in templates.items()
        if value.boundary is not None
    }
    fields = transfer_cell_fields(
        state.fields, grid, boundary_conditions=boundaries
    )
    return SimulationState(
        fields, history=TimeHistory.fresh(state.history.memories)
    )
