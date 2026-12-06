"""Prepared slip channel shared by the coupling-stage tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from tests.helpers.cases import build_flow_case

from gridfoam.algorithm import CouplingState
from gridfoam.meta.field_names import PHI, PRESSURE, VELOCITY
from gridfoam.runner.runner import Runner
from gridfoam.runner.simulation import Simulation


@pytest.fixture
def case(tmp_path: Path) -> Simulation:
    """Prepared SIMPLE slip channel."""
    return Runner.from_config(build_flow_case(tmp_path)).prepare()


@pytest.fixture
def state(case: Simulation) -> CouplingState:
    """Uniform slip-channel flow at the start of the first iteration."""
    assert case.state.turbulence_state is not None
    nu = case.molecular_viscosity(case.fields, case.state.turbulence_state.nu)
    turbulence = replace(case.state.turbulence_state, nu=nu, nu_eff=None)
    return CouplingState(
        case.fields[VELOCITY],
        case.fields[PRESSURE],
        case.fluxes[PHI],
        nu,
        turbulence_state=turbulence,
    )
