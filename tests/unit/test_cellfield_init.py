"""Explicit values initialise a cell field and keep its component axes."""

from __future__ import annotations

import math

import pytest
import torch
from tests.helpers.grids import make_grid

from gridfoam.core.fields import CellField
from gridfoam.meta.field_names import PRESSURE, VELOCITY, field_name
from gridfoam.utils.dimensions import dimKinematicPressure, dimless, dimVelocity


def test_uniform_fills_every_cell_from_the_value() -> None:
    """``uniform`` broadcasts the value and stores its dimension."""
    grid = make_grid()
    velocity = torch.tensor(
        [1.5, 0.0, 0.0],
        dtype=grid.dtype,
        device=grid.device,
    )
    field = CellField.uniform(grid, velocity, dimVelocity, name=VELOCITY)
    torch.testing.assert_close(field.data, velocity.expand_as(field.data))
    assert field.dimension == dimVelocity
    assert field.component_shape == (3,)
    assert field.name == VELOCITY


def test_zeros_starts_at_zero() -> None:
    """``zeros`` is a zero field of the requested dimension."""
    grid = make_grid()
    field = CellField.zeros(grid, dimKinematicPressure, name=PRESSURE)
    torch.testing.assert_close(field.data, torch.zeros_like(field.data))
    assert field.dimension == dimKinematicPressure
    assert field.component_shape == ()


def test_cellfield_data_can_be_filled_in_place() -> None:
    """The cell tensor of a frozen field can be written in place."""
    grid = make_grid()
    field = CellField.zeros(grid, dimless, name=field_name("k"))
    field.data.fill_(1.25)
    torch.testing.assert_close(
        field.data,
        torch.full_like(field.data, 1.25),
    )


def test_cellfield_rejects_the_wrong_cell_count() -> None:
    """The leading axis must contain one row per cell."""
    grid = make_grid()
    data = torch.zeros(
        (grid.num_cells + 1, 3),
        dtype=grid.dtype,
        device=grid.device,
    )
    with pytest.raises(ValueError, match="cells"):
        CellField(grid, data, dimVelocity, name=VELOCITY)


def test_tensor_component_axes_survive_a_vtk_style_flatten() -> None:
    """A rank-2 value stays rank 2; a C-order copy is what VTK stores."""
    grid = make_grid()
    value = torch.arange(
        1,
        10,
        dtype=grid.dtype,
        device=grid.device,
    ).reshape(3, 3)
    stress = CellField.uniform(
        grid,
        value,
        dimless,
        name=field_name("stress"),
    )
    torch.testing.assert_close(stress.data, value.expand_as(stress.data))
    flat = stress.data.detach().reshape(
        grid.num_cells,
        math.prod(stress.component_shape),
    )
    assert flat.shape == (grid.num_cells, 9)
    assert stress.data.shape == (grid.num_cells, 3, 3)
    assert stress.component_shape == (3, 3)
