"""Axis-projected grid construction, empty patches and device copies."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.meta.enums import DomainBoundaryPatch


def _volumes(grid: AxisProjectedGrid) -> Tensor:
    return grid.to(grid.device).cell_volumes


class TestErrorHandling:
    """``create`` accepts only a fluxel axis-projected mesh."""

    @pytest.mark.untyped_input
    def test_create_with_foreign_mesh_raises(self) -> None:
        with pytest.raises(TypeError, match="CfdAxisProjectedMesh"):
            AxisProjectedGrid.create(
                object(),  # type: ignore[arg-type]
                dtype=torch.float64,
                device=torch.device("cpu"),
            )


class TestNumerics:
    """Cell counts, box volume, empty areas and device copies."""

    def test_uniform_mesh_cell_count_and_center_shape(self) -> None:
        grid = make_grid((4, 4, 1))
        assert grid.num_cells == 16
        assert grid.cell_centers.shape == (16, 3)

    def test_cell_volumes_fill_the_box(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        total = cartesian_grid.cell_volumes.sum()
        expected = torch.tensor(0.1, dtype=total.dtype, device=total.device)
        torch.testing.assert_close(total, expected)
        assert cartesian_grid.num_cells == cartesian_grid.cell_centers.shape[0]

    def test_with_empty_patches_zeroes_areas_on_a_copy(self) -> None:
        grid = make_grid(empty=())
        patch = DomainBoundaryPatch.Z_MINUS
        assert grid.patches[patch][0].Sf.abs().sum() > 0
        emptied = grid.with_empty_patches((patch,))
        assert emptied.patches[patch][0].Sf.abs().sum() == 0
        assert grid.patches[patch][0].Sf.abs().sum() > 0
        assert emptied.with_empty_patches(()) is emptied

    def test_to_copies_geometry_onto_the_requested_device(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        moved = cartesian_grid.to("cpu")
        assert moved.device.type == "cpu"
        assert moved.num_cells == cartesian_grid.num_cells
        torch.testing.assert_close(
            moved.cell_centers, cartesian_grid.cell_centers
        )
        assert moved.owner.shape == cartesian_grid.owner.shape

    @pytest.mark.gpu
    def test_volumes_match_cuda(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        assert_matches_cuda(_volumes, cartesian_grid)
