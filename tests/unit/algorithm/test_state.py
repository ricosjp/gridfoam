"""Read-only named fields of ``CouplingState``."""

from __future__ import annotations

import pytest
from tests.helpers.grids import make_grid

from gridfoam.algorithm import CouplingState
from gridfoam.core.fields import CellField, FaceField
from gridfoam.meta.field_names import FieldName
from gridfoam.utils.dimensions import (
    dimKinematicPressure,
    dimVelocity,
    dimViscosity,
    dimVolumetricFlux,
)


def _state() -> CouplingState:
    grid = make_grid()
    return CouplingState(
        CellField.zeros(grid, dimVelocity, (3,)),
        CellField.zeros(grid, dimKinematicPressure),
        FaceField.zeros(grid, dimVolumetricFlux),
        CellField.zeros(grid, dimViscosity),
    )


class TestErrorHandling:
    def test_named_fields_and_fluxes_are_read_only(self) -> None:
        state = _state()
        with pytest.raises(TypeError):
            state.fields[FieldName("x")] = state.pressure  # type: ignore[index]
        with pytest.raises(TypeError):
            state.fluxes[FieldName("x")] = state.phi  # type: ignore[index]


class TestNumerics:
    def test_with_fields_adds_to_a_copy_and_keeps_the_original(self) -> None:
        state = _state()
        extra = state.pressure.with_name(FieldName("T"))
        updated = state.with_fields({FieldName("T"): extra})
        assert updated.fields[FieldName("T")] is extra
        assert FieldName("T") not in state.fields
