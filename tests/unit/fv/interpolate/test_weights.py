"""Two-point weights and the hanging-face correction."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.fields import linear_scalar_field
from tests.helpers.grids import refined_grid
from torch import Tensor

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.interpolate.weights import (
    correct_hanging_values,
    linear_face_values,
    sn_grad_hanging_correction,
)


def _corrected_face_x(grid: AxisProjectedGrid) -> Tensor:
    field = linear_scalar_field(grid)
    base = linear_face_values(grid, field.data)
    gradient = torch.zeros(
        grid.num_cells, 3, dtype=grid.dtype, device=grid.device
    )
    gradient[:, 0] = 1.0
    return correct_hanging_values(grid, base, gradient)


def _zero_correction(grid: AxisProjectedGrid) -> Tensor:
    gradient = torch.zeros(
        grid.num_cells, 3, dtype=grid.dtype, device=grid.device
    )
    return sn_grad_hanging_correction(grid, gradient)


class TestErrorHandling:
    """A hanging-face correction indexes every adjacent cell."""

    def test_short_gradient_raises_index_error(self) -> None:
        grid = refined_grid()
        base = torch.zeros(
            grid.internal.num_single_faces, dtype=grid.dtype, device=grid.device
        )
        gradient = torch.zeros(1, 3, dtype=grid.dtype, device=grid.device)
        with pytest.raises(IndexError):
            correct_hanging_values(grid, base, gradient)


class TestNumerics:
    """A linear field is exact at face centers after the hanging correction."""

    def test_nonhanging_faces_match_the_face_center(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        grid = cartesian_grid
        values = linear_face_values(grid, linear_scalar_field(grid).data)
        centers = grid.face_centers[grid.internal.single_idx, 0]
        hanging = torch.zeros(
            grid.internal.num_single_faces, dtype=torch.bool, device=grid.device
        )
        hanging[grid.internal.hang_idx] = True
        torch.testing.assert_close(values[~hanging], centers[~hanging])

    def test_exact_gradient_recovers_the_face_center(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        grid = cartesian_grid
        expected = grid.face_centers[grid.internal.single_idx, 0]
        torch.testing.assert_close(_corrected_face_x(grid), expected)

    def test_zero_gradient_has_no_hanging_correction(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        correction = _zero_correction(cartesian_grid)
        torch.testing.assert_close(correction, torch.zeros_like(correction))

    @pytest.mark.gpu
    def test_face_center_matches_cuda(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        assert_matches_cuda(_corrected_face_x, cartesian_grid)

    @pytest.mark.gpu
    def test_zero_correction_matches_cuda(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        assert_matches_cuda(_zero_correction, cartesian_grid)
