"""Cell and face fields report a scalar or vector component shape."""

from __future__ import annotations

from tests.helpers.fields import linear_scalar_field

from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.utils.dimensions import dimless, dimVelocity


def test_component_shape_reports_scalar_and_vector(
    small_axis_projected_grid: AxisProjectedGrid,
) -> None:
    """A scalar component shape is ``()`` and a vector shape is ``(3,)``."""
    grid = small_axis_projected_grid
    scalar = CellField.zeros(grid, dimless)
    vector = CellField.zeros(grid, dimVelocity, (3,))
    assert scalar.component_shape == ()
    assert scalar.is_scalar
    assert vector.component_shape == (3,)
    assert not vector.is_scalar
    assert FaceField.zeros(grid, dimless).component_shape == ()
    assert FaceField.zeros(grid, dimVelocity, (3,)).component_shape == (3,)

    linear = linear_scalar_field(grid)
    assert linear.component_shape == ()
    assert linear.is_scalar
