"""Fixtures for end-to-end force checks on a closed Cartesian box."""

from __future__ import annotations

import pytest
from tests.helpers import make_grid

from gridfoam.core.grid.axis_projected import AxisProjectedGrid


@pytest.fixture
def closed_box_grid() -> AxisProjectedGrid:
    """Return a unit cube whose six domain faces all have area.

    Returns
    -------
    AxisProjectedGrid
        ``4 x 4 x 4`` mesh with no empty patches.
    """
    return make_grid(
        (4, 4, 4),
        upper=(1.0, 1.0, 1.0),
        empty=(),
    )
