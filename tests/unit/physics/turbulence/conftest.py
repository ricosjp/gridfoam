"""Shear-flow fixture shared by the turbulence tests."""

from __future__ import annotations

import pytest
from tests.helpers.grids import make_grid
from tests.helpers.shear_flow import ShearFlow


@pytest.fixture
def flow() -> ShearFlow:
    """Simple shear on the default ``4 x 4`` grid."""
    return ShearFlow(make_grid())
