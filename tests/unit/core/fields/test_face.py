"""Face-field packing, patch access, area contraction and arithmetic."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.meta.enums import BoundaryKind, DomainBoundaryPatch, FaceSide
from gridfoam.utils.dimensions import dimLength, dimless


def _unit_x(grid: AxisProjectedGrid) -> FaceField:
    """Face vectors ``(1, 0, 0)``."""
    direction = torch.tensor(
        [1.0, 0.0, 0.0], dtype=grid.dtype, device=grid.device
    )
    return FaceField.zeros(grid, dimLength, (3,)).map(
        lambda values: values + direction
    )


def _flux_x(grid: AxisProjectedGrid) -> Tensor:
    return _unit_x(grid).dot_Sf().single


def _area_x(grid: AxisProjectedGrid) -> Tensor:
    return grid.internal.Sf_s[:, 0]


class TestErrorHandling:
    """Rejected packed rows, omitted shapes and foreign grids."""

    def test_wrong_packed_row_count_raises(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        packed = torch.zeros(3, dtype=cartesian_grid.dtype)
        with pytest.raises(ValueError, match="packed rows"):
            FaceField.from_packed(cartesian_grid, packed, dimless)

    def test_from_faces_without_values_or_shape_raises(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        with pytest.raises(ValueError, match="component_shape"):
            FaceField.from_faces(cartesian_grid, dimless)

    def test_on_grid_with_different_face_count_raises(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = FaceField.zeros(cartesian_grid, dimless)
        with pytest.raises(ValueError, match="same internal faces"):
            field.on_grid(make_grid((5, 4, 1)))


class TestNumerics:
    """Area magnitudes, packing, ``U · Sf`` and arithmetic."""

    def test_with_time_history_restores_what_arithmetic_drops(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        archived = FaceField.filled(cartesian_grid, dimless, 1.0)
        archived = archived.store_old_time(0.5)
        difference = archived - FaceField.filled(cartesian_grid, dimless, 0.25)
        assert difference.old_time is None
        restored = difference.with_time_history(archived)
        assert restored.old_time is archived.old_time
        assert restored.delta_t0 == archived.delta_t0
        torch.testing.assert_close(restored.single, difference.single)

    def test_filled_sets_every_face(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        filled = FaceField.filled(cartesian_grid, dimless, 3.0)
        torch.testing.assert_close(
            filled.single, torch.full_like(filled.single, 3.0)
        )
        torch.testing.assert_close(
            filled.domain, torch.full_like(filled.domain, 3.0)
        )

    def test_mag_sf_is_area_vector_norm(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        grid = cartesian_grid
        areas = FaceField.mag_Sf(grid)
        torch.testing.assert_close(
            areas.single, torch.linalg.vector_norm(grid.internal.Sf_s, dim=1)
        )
        domain = grid.boundary_Sf(BoundaryKind.DOMAIN, FaceSide.OWNER)
        torch.testing.assert_close(
            areas.domain, torch.linalg.vector_norm(domain, dim=1)
        )

    def test_pack_then_from_packed_round_trips(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        grid = cartesian_grid
        single = torch.full(
            (grid.internal.num_single_faces,), 1.0, dtype=grid.dtype
        )
        domain = torch.full(
            (grid.boundary_side_size(BoundaryKind.DOMAIN),),
            2.0,
            dtype=grid.dtype,
        )
        original = FaceField.from_faces(
            grid, dimless, single=single, domain=domain
        )
        restored = FaceField.from_packed(grid, original.pack(), dimless)
        torch.testing.assert_close(restored.single, single)
        torch.testing.assert_close(restored.domain, domain)

    def test_unit_vector_contracts_to_x_area(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        grid = cartesian_grid
        torch.testing.assert_close(_flux_x(grid), _area_x(grid))

    def test_sum_adds_face_values(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        grid = cartesian_grid
        summed = FaceField.filled(grid, dimless, 1.0) + FaceField.filled(
            grid, dimless, 2.0
        )
        torch.testing.assert_close(
            summed.single, torch.full_like(summed.single, 3.0)
        )

    def test_scale_multiplies_values_and_drops_history(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        scaled = (
            FaceField.filled(cartesian_grid, dimless, 3.0)
            .store_old_time(0.1)
            .scale(2.0)
        )
        torch.testing.assert_close(
            scaled.domain, torch.full_like(scaled.domain, 6.0)
        )
        assert scaled.old_time is None

    def test_on_grid_keeps_internal_values(self) -> None:
        grid = make_grid()
        other = make_grid()
        field = FaceField.filled(grid, dimless, 3.0)
        moved = field.on_grid(other)
        torch.testing.assert_close(moved.single, field.single)
        assert moved.grid is other

    def test_on_patch_reads_the_patch_faces(self) -> None:
        grid = make_grid()
        (patch,) = grid.patches[DomainBoundaryPatch.X_MINUS]
        field = FaceField.zeros(grid, dimless)
        domain = torch.arange(
            field.domain.shape[0], dtype=grid.dtype, device=grid.device
        )
        field = field.with_boundary_side(
            BoundaryKind.DOMAIN, FaceSide.OWNER, domain
        )
        torch.testing.assert_close(field.on_patch(patch), domain[patch.idx])

    @pytest.mark.gpu
    def test_area_contraction_matches_cuda(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        assert_matches_cuda(_flux_x, cartesian_grid)
