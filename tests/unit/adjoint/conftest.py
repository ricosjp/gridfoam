"""Lid-driven cavity fixture shared by the adjoint tests."""

from __future__ import annotations

import pytest
from tests.helpers.cavity import Cavity, make_cavity


@pytest.fixture
def cavity() -> Cavity:
    """Cavity on the default grid with linear Gauss schemes."""
    return make_cavity()
