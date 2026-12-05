"""Field construction shared by the direct operator experiments."""

from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config import ConditionConfig
from gridfoam.meta.field_names import FieldName
from gridfoam.runner.fields import create_fields


def cell_field(
    grid: IGrid, name: FieldName, condition: ConditionConfig
) -> CellField:
    """Expand configured patch selectors and construct an unevaluated field."""
    return create_fields(grid, {name: condition})[name]


def hot_blob(field: CellField) -> CellField:
    """Set T=1 in the box [-1,1] x [-1,1] x [1,3]."""
    x, y, z = field.grid.cell_centers.unbind(dim=-1)
    mask = (x.abs() <= 1.0) & (y.abs() <= 1.0) & (z >= 1.0) & (z <= 3.0)
    return correct_boundary(field.with_data(field.data.masked_fill(mask, 1.0)))
