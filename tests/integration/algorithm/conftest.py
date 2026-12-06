"""Perturbed slip-channel run and a stub turbulence model."""

from __future__ import annotations

from collections.abc import Callable
from typing import final, override

import pytest
import torch

from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolvePass, TimeLevel
from gridfoam.fv.operators.flux import flux
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import PHI, VELOCITY
from gridfoam.physics.turbulence.interfaces import ITurbulenceModel
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.runner.runner import Runner
from gridfoam.runner.simulation import Simulation
from gridfoam.runner.state import RunState

_PASS = SolvePass()
_STEADY = TimeLevel()


def _perturb(case: Simulation) -> None:
    """Replace the uniform start by a smooth, non-solenoidal velocity."""
    velocity = case.fields[VELOCITY]
    x = velocity.grid.cell_centers
    bump = 0.3 * torch.sin(3.0 * x[:, 0]) * torch.cos(2.0 * x[:, 1])
    data = velocity.data + torch.stack(
        [bump, 0.5 * bump, torch.zeros_like(bump)], dim=1
    )
    perturbed = correct_boundary(velocity.with_data(data))
    case.state = case.state.with_fields({VELOCITY: perturbed}).with_fluxes(
        {PHI: flux(perturbed).with_name(PHI)}
    )


@pytest.fixture
def perturbed_steps() -> Callable[[GridfoamConfig], list[RunState]]:
    """Run a case from a perturbed start and return each completed step.

    The uniform slip-channel flow is an exact solution, so the velocity
    is perturbed by a smooth bump whose flux has an order-one divergence.

    Returns
    -------
    callable
        ``perturbed_steps(config) -> list[RunState]``.
    """

    def run(config: GridfoamConfig) -> list[RunState]:
        runner = Runner.from_config(config)
        case = runner.prepare()
        _perturb(case)
        return list(runner.iterate(case))

    return run


@final
class _StubTurbulence(ITurbulenceModel):
    """Model that is only swapped in, never run."""

    @override
    def momentum_viscosity(
        self, state: TurbulenceState, velocity: CellField, phi: FaceField
    ) -> TurbulenceState:
        return state

    @override
    def correct(
        self,
        velocity: CellField,
        phi: FaceField,
        state: TurbulenceState,
        solve_pass: SolvePass = _PASS,
        time: TimeLevel = _STEADY,
    ) -> TurbulenceState:
        return state


@pytest.fixture
def turbulence_model() -> ITurbulenceModel:
    """Stub model for checking that ``with_turbulence`` installs it."""
    return _StubTurbulence()
