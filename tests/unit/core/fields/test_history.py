"""``oldTime`` depth shared by cell and face fields."""

from __future__ import annotations

import math

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from torch import Tensor

from gridfoam.core.fields._history import retained_old_time, store_old_time
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.utils.dimensions import dimless


def _chain(grid: AxisProjectedGrid) -> CellField:
    """Three stored steps whose values are 1, then 2, then 3."""
    field = CellField.zeros(grid, dimless)
    for step, value in ((0.1, 1.0), (0.2, 2.0), (0.3, 3.0)):
        data = torch.full(
            (grid.num_cells,), value, dtype=grid.dtype, device=grid.device
        )
        field = store_old_time(field.with_data(data), step, levels=2)
    return field


def _oldest(grid: AxisProjectedGrid) -> Tensor:
    archived = _chain(grid).old_time
    assert archived is not None and archived.old_time is not None
    return archived.old_time.data


class TestErrorHandling:
    """A nonzero archive requires a finite positive step."""

    @pytest.mark.parametrize("dt", [0.0, -0.5, math.inf, math.nan])
    def test_nonpositive_step_is_rejected(
        self, cartesian_grid: AxisProjectedGrid, dt: float
    ) -> None:
        field = CellField.zeros(cartesian_grid, dimless)
        with pytest.raises(ValueError, match="finite positive"):
            store_old_time(field, dt, 1)


class TestNumerics:
    """Archived values and the depth requested by the caller."""

    def test_two_levels_drop_the_oldest_step(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = _chain(cartesian_grid)
        assert field.delta_t0 == 0.3
        assert field.old_time is not None
        assert field.old_time.old_time is not None
        torch.testing.assert_close(
            field.old_time.data, torch.full_like(field.data, 3.0)
        )
        torch.testing.assert_close(
            field.old_time.old_time.data, torch.full_like(field.data, 2.0)
        )
        assert field.old_time.old_time.old_time is None

    def test_zero_levels_clear_history(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = _chain(cartesian_grid)
        cleared = store_old_time(field, 0.0, 0)
        assert cleared.old_time is None
        torch.testing.assert_close(cleared.data, field.data)
        assert retained_old_time(field.old_time, 0) is None
        assert retained_old_time(None, 2) is None

    def test_face_archive_keeps_the_face_values(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        face = FaceField.filled(cartesian_grid, dimless, 4.0)
        archived = face.store_old_time(0.25)
        assert archived.delta_t0 == 0.25
        assert archived.old_time is not None
        torch.testing.assert_close(archived.old_time.single, face.single)

    @pytest.mark.gpu
    def test_archived_values_match_cuda(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        assert_matches_cuda(_oldest, cartesian_grid)
