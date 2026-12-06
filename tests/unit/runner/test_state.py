"""Accessors and defaults of the completed-step record."""

from __future__ import annotations

import dataclasses

import pytest
import torch
from tests.helpers.grids import make_grid

from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.meta.field_names import (
    P_RGH,
    PHI,
    PRESSURE,
    VELOCITY,
    FieldName,
)
from gridfoam.runner.state import RunState
from gridfoam.utils.dimensions import (
    dimKinematicPressure,
    dimVelocity,
    dimVolumetricFlux,
)


@pytest.fixture
def grid() -> AxisProjectedGrid:
    return make_grid()


def _state(
    grid: AxisProjectedGrid, *, pressure_name: FieldName = PRESSURE
) -> RunState:
    fields = {
        VELOCITY: CellField.uniform(
            grid, [1.0, 0.0, 0.0], dimVelocity, name=VELOCITY
        ),
        PRESSURE: CellField.uniform(
            grid, 1.0, dimKinematicPressure, name=PRESSURE
        ),
        P_RGH: CellField.uniform(grid, 2.0, dimKinematicPressure, name=P_RGH),
    }
    fluxes = {PHI: FaceField.filled(grid, dimVolumetricFlux, 3.0, name=PHI)}
    return RunState(
        index=1,
        time=0.5,
        delta_t=0.5,
        fields=fields,
        fluxes=fluxes,
        records=(),
        converged=False,
        pressure_name=pressure_name,
    )


class TestErrorHandling:
    """Missing entries and assignments to a completed step are rejected."""

    def test_missing_accessor_entry_raises_key_error(
        self, grid: AxisProjectedGrid
    ) -> None:
        state = dataclasses.replace(_state(grid), fields={})
        with pytest.raises(KeyError):
            _ = state.velocity

    def test_state_is_frozen(self, grid: AxisProjectedGrid) -> None:
        state = _state(grid)
        with pytest.raises(dataclasses.FrozenInstanceError):
            state.index = 2  # type: ignore[misc]


class TestNumerics:
    """Named properties select entries; optional diagnostics default empty."""

    def test_velocity_is_the_configured_field(
        self, grid: AxisProjectedGrid
    ) -> None:
        state = _state(grid)
        assert state.velocity is state.fields[VELOCITY]
        assert state.velocity.component_shape == (3,)

    @pytest.mark.parametrize(
        ("pressure_name", "value"),
        [(PRESSURE, 1.0), (P_RGH, 2.0)],
        ids=["static", "reduced"],
    )
    def test_pressure_follows_pressure_name(
        self,
        grid: AxisProjectedGrid,
        pressure_name: FieldName,
        value: float,
    ) -> None:
        pressure = _state(grid, pressure_name=pressure_name).pressure
        assert pressure.name == pressure_name
        torch.testing.assert_close(
            pressure.data, torch.full_like(pressure.data, value)
        )

    def test_phi_is_the_volume_flux(self, grid: AxisProjectedGrid) -> None:
        state = _state(grid)
        assert state.phi is state.fluxes[PHI]
        assert float(state.phi.single[0]) == 3.0

    def test_optional_records_default_to_empty(
        self, grid: AxisProjectedGrid
    ) -> None:
        state = _state(grid)
        assert state.forces is None
        assert state.continuity is None
        assert dict(state.regions) == {}

    def test_mappings_are_read_only(self, grid: AxisProjectedGrid) -> None:
        state = _state(grid)
        with pytest.raises(TypeError):
            state.regions["mean"] = torch.zeros(())  # type: ignore[index]
        with pytest.raises(TypeError):
            state.fields[PHI] = state.velocity  # type: ignore[index]
