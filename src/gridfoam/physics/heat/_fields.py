"""Field helpers shared by the heat modules."""

from __future__ import annotations

from gridfoam.boundary.correct import (
    correct_boundary,
)
from gridfoam.core.fields import CellField
from gridfoam.meta.field_names import (
    FieldName,
)


def corrected_scalar(field: CellField, label: FieldName) -> CellField:
    """Ensure a scalar field has an evaluated boundary."""
    if not field.is_scalar:
        raise ValueError(f"{label} must be a scalar cell field")
    boundary = field.boundary
    if boundary is not None and boundary.values is not None:
        return field
    return correct_boundary(field)
