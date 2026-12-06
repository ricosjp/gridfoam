"""Immutable turbulence state and its transported-field updates."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from gridfoam.meta.field_names import EPSILON, K
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.utils.dimensions import (
    dimTurbulentDissipationRate,
    dimTurbulentKineticEnergy,
)

if TYPE_CHECKING:
    from tests.unit.physics.turbulence.conftest import ShearFlow


def _k_epsilon_state(flow: ShearFlow) -> TurbulenceState:
    return TurbulenceState(
        flow.nu(),
        {
            K: flow.scalar("k", 2.0, dimTurbulentKineticEnergy),
            EPSILON: flow.scalar("epsilon", 0.5, dimTurbulentDissipationRate),
        },
    )


class TestErrorHandling:
    def test_transported_mapping_cannot_be_assigned_to(
        self, flow: ShearFlow
    ) -> None:
        state = _k_epsilon_state(flow)
        with pytest.raises(TypeError):
            state.transported[K] = state.transported[EPSILON]  # type: ignore[index]


class TestNumerics:
    def test_with_transported_replaces_one_field_and_keeps_the_others(
        self, flow: ShearFlow
    ) -> None:
        state = _k_epsilon_state(flow)
        new_k = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
        updated = state.with_transported({K: new_k})
        assert updated.get(K) is new_k
        assert updated.get(EPSILON) is state.get(EPSILON)
        assert state.get(K) is not new_k
