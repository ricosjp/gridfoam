"""Stub turbulence model for the ``with_turbulence`` checks."""

from __future__ import annotations

from typing import final, override

import pytest

from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolvePass, TimeLevel
from gridfoam.physics.turbulence.interfaces import ITurbulenceModel
from gridfoam.physics.turbulence.state import TurbulenceState

_PASS = SolvePass()
_STEADY = TimeLevel()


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
