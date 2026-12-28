"""Slip channel shared by potential-flow and coupling tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.helpers.cases import build_flow_case

from gridfoam.runner.runner import Runner
from gridfoam.runner.simulation import Simulation


@pytest.fixture
def case(tmp_path: Path) -> Simulation:
    """Prepared SIMPLE slip channel."""
    return Runner.from_config(build_flow_case(tmp_path)).prepare()
