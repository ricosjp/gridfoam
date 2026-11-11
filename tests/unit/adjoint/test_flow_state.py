"""Packing of velocity, pressure and flux for replayed iterations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from tests.helpers.grids import make_grid

from gridfoam.adjoint import FlowState
from gridfoam.core.fields import CellField, FaceField, require_boundary
from gridfoam.meta.field_names import FieldName
from gridfoam.utils.dimensions import dimKinematicPressure, dimVolumetricFlux

if TYPE_CHECKING:
    from tests.unit.adjoint.conftest import Cavity

N_BLOCKS = 2 * 7 + 1


class TestErrorHandling:
    """Mismatched grids, shapes and layouts are rejected."""

    def test_fields_must_share_a_grid(self, cavity: Cavity) -> None:
        state = cavity.flow_state()
        other = make_grid()
        pressure = CellField.zeros(
            other, dimKinematicPressure, name=FieldName("p")
        )
        with pytest.raises(ValueError, match="share one grid"):
            FlowState(state.velocity, pressure, state.phi)

    def test_flux_must_share_the_grid(self, cavity: Cavity) -> None:
        state = cavity.flow_state()
        phi = FaceField.zeros(make_grid(), dimVolumetricFlux)
        with pytest.raises(ValueError, match="share one grid"):
            FlowState(state.velocity, state.pressure, phi)

    def test_velocity_must_be_a_vector(self, cavity: Cavity) -> None:
        state = cavity.flow_state()
        with pytest.raises(ValueError, match="vector U and scalar"):
            FlowState(state.pressure, state.pressure, state.phi)

    def test_pressure_must_be_a_scalar(self, cavity: Cavity) -> None:
        state = cavity.flow_state()
        with pytest.raises(ValueError, match="vector U and scalar"):
            FlowState(state.velocity, state.velocity, state.phi)

    def test_flux_must_be_a_scalar(self, cavity: Cavity) -> None:
        state = cavity.flow_state()
        vector_flux = FaceField.zeros(
            cavity.grid, dimVolumetricFlux, (3,), name=FieldName("phi")
        )
        with pytest.raises(ValueError, match="vector U and scalar"):
            FlowState(state.velocity, state.pressure, vector_flux)

    @pytest.mark.parametrize("length", [0, 1, N_BLOCKS - 1, N_BLOCKS + 1])
    def test_with_tensors_checks_the_layout(
        self, cavity: Cavity, length: int
    ) -> None:
        state = cavity.flow_state()
        packed = state.tensors()
        padded = (packed * 2)[:length]
        with pytest.raises(ValueError, match="invalid flow tensor state"):
            state.with_tensors(padded)

    @pytest.mark.parametrize("which", ["velocity", "pressure"])
    def test_uncorrected_boundary_cannot_be_packed(
        self, cavity: Cavity, which: str
    ) -> None:
        state = cavity.flow_state()
        bare_velocity = CellField.zeros(
            cavity.grid, state.velocity.dimension, (3,), name=FieldName("U")
        )
        bare_pressure = CellField.zeros(
            cavity.grid, dimKinematicPressure, name=FieldName("p")
        )
        broken = FlowState(
            bare_velocity if which == "velocity" else state.velocity,
            bare_pressure if which == "pressure" else state.pressure,
            state.phi,
        )
        with pytest.raises(ValueError, match="no corrected boundary"):
            broken.tensors()


class TestPacking:
    """Tensors hold cell values, boundary evaluations and fluxes."""

    def test_layout(self, cavity: Cavity) -> None:
        packed = cavity.flow_state().tensors()
        assert len(packed) == N_BLOCKS
        assert all(isinstance(value, torch.Tensor) for value in packed)

    def test_cell_values_lead_each_field_block(self, cavity: Cavity) -> None:
        state = cavity.flow_state()
        packed = state.tensors()
        torch.testing.assert_close(packed[0], state.velocity.data)
        torch.testing.assert_close(packed[7], state.pressure.data)

    def test_boundary_evaluation_is_part_of_the_state(
        self, cavity: Cavity
    ) -> None:
        state = cavity.flow_state(lid_speed=2.0)
        packed = state.tensors()
        psi = require_boundary(state.velocity).psi.pack()
        torch.testing.assert_close(packed[1], psi)
        assert float(psi[:, 0].max()) == pytest.approx(2.0)

    def test_flux_is_packed_last(self, cavity: Cavity) -> None:
        state = cavity.flow_state()
        torch.testing.assert_close(state.tensors()[-1], state.phi.pack())

    def test_round_trip_reproduces_every_block(self, cavity: Cavity) -> None:
        state = cavity.flow_state(lid_speed=1.5)
        rebuilt = state.with_tensors(state.tensors())
        for before, after in zip(
            state.tensors(), rebuilt.tensors(), strict=True
        ):
            torch.testing.assert_close(after, before)

    def test_round_trip_reproduces_fields(self, cavity: Cavity) -> None:
        state = cavity.flow_state()
        rebuilt = state.with_tensors(state.tensors())
        torch.testing.assert_close(rebuilt.velocity.data, state.velocity.data)
        torch.testing.assert_close(rebuilt.phi.single, state.phi.single)
        assert rebuilt.velocity.name == state.velocity.name
        assert rebuilt.phi.name == state.phi.name
        assert rebuilt.phi.dimension == state.phi.dimension


class TestRebuilding:
    """New tensors replace values while the template keeps its conditions."""

    def test_new_values_replace_the_template(self, cavity: Cavity) -> None:
        state = cavity.flow_state()
        packed = list(state.tensors())
        packed[0] = torch.full_like(packed[0], 0.25)
        packed[7] = torch.full_like(packed[7], -3.0)
        rebuilt = state.with_tensors(tuple(packed))
        assert bool((rebuilt.velocity.data == 0.25).all())
        assert bool((rebuilt.pressure.data == -3.0).all())
        assert bool((state.velocity.data == 0.0).all())

    def test_boundary_conditions_come_from_the_template(
        self, cavity: Cavity
    ) -> None:
        state = cavity.flow_state()
        rebuilt = state.with_tensors(state.tensors())
        assert state.velocity.boundary is not None
        assert rebuilt.velocity.boundary is not None
        assert (
            rebuilt.velocity.boundary.patches is state.velocity.boundary.patches
        )

    def test_time_history_is_dropped(self, cavity: Cavity) -> None:
        state = cavity.flow_state()
        stored = FlowState(
            state.velocity.store_old_time(0.1).store_prev_iter(),
            state.pressure,
            state.phi,
        )
        rebuilt = stored.with_tensors(stored.tensors())
        assert rebuilt.velocity.old_time is None
        assert rebuilt.velocity.prev_iter is None
        assert rebuilt.velocity.delta_t0 is None

    def test_gradient_flows_through_the_packed_state(
        self, cavity: Cavity
    ) -> None:
        state = cavity.flow_state()
        packed = tuple(
            value.clone().requires_grad_() for value in state.tensors()
        )
        rebuilt = state.with_tensors(packed)
        (rebuilt.velocity.data.sum() + rebuilt.phi.single.sum()).backward()
        assert packed[0].grad is not None
        assert bool((packed[0].grad == 1.0).all())
        assert packed[-1].grad is not None
        assert float(packed[-1].grad.sum()) == pytest.approx(
            float(rebuilt.phi.single.numel())
        )
