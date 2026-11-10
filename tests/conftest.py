"""Shared pytest fixtures for gridfoam tests."""

from __future__ import annotations

import pytest

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from tests.helpers.grids import make_grid


@pytest.fixture(scope="session")
def small_axis_projected_grid() -> AxisProjectedGrid:
    """Session-scoped Cartesian column used by fast unit tests.

    The spanwise patches are empty, so the grid is a one-cell-thick
    square in x and y.
    """
    return make_grid()
