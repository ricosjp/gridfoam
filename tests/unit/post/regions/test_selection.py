"""Cell selections by box or explicit mask."""

from __future__ import annotations

import math

import pytest
import torch
from tests.helpers.grids import make_grid

from gridfoam.core.fields import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.meta.field_names import FieldName
from gridfoam.post.regions import (
    BoxRegion,
    CellSelection,
    IRegion,
    MaskRegion,
)
from gridfoam.utils.dimensions import dimless


@pytest.fixture
def grid() -> AxisProjectedGrid:
    return make_grid()


def _scalar(grid: AxisProjectedGrid) -> CellField:
    data = torch.arange(grid.num_cells, dtype=grid.dtype)
    return CellField(grid, data, dimless, name=FieldName("s"))


class TestErrorHandling:
    """Malformed masks and boxes are rejected."""

    @pytest.mark.parametrize(
        "mask",
        [
            torch.ones(16),
            torch.ones(16, dtype=torch.int64),
            torch.ones(15, dtype=torch.bool),
            torch.ones(16, 1, dtype=torch.bool),
        ],
        ids=["float", "int", "short", "two-dimensional"],
    )
    def test_invalid_mask(
        self, grid: AxisProjectedGrid, mask: torch.Tensor
    ) -> None:
        with pytest.raises(ValueError, match="boolean with one entry"):
            CellSelection(grid, mask)

    def test_empty_mask(self, grid: AxisProjectedGrid) -> None:
        with pytest.raises(ValueError, match="no cell"):
            CellSelection(grid, torch.zeros(16, dtype=torch.bool))

    @pytest.mark.parametrize(
        ("lower", "upper", "message"),
        [
            ((0.0, 0.0), (1.0, 1.0, 1.0), "three coordinates"),
            ((0.0, 0.0, 0.0), (1.0, 1.0), "three coordinates"),
            ((math.nan, 0.0, 0.0), (1.0, 1.0, 1.0), "finite"),
            ((0.0, 0.0, 0.0), (math.inf, 1.0, 1.0), "finite"),
            ((0.0, 0.0, 0.0), (1.0, 0.0, 1.0), "below upper"),
            ((0.0, 2.0, 0.0), (1.0, 1.0, 1.0), "below upper"),
        ],
        ids=["short-lower", "short-upper", "nan", "inf", "flat", "inverted"],
    )
    @pytest.mark.untyped_input
    def test_invalid_box(
        self,
        lower: tuple[float, ...],
        upper: tuple[float, ...],
        message: str,
    ) -> None:
        with pytest.raises(ValueError, match=message):
            BoxRegion(lower, upper)  # type: ignore[arg-type]

    def test_box_without_cell_centers(self, grid: AxisProjectedGrid) -> None:
        box = BoxRegion((2.0, 2.0, 2.0), (3.0, 3.0, 3.0))
        with pytest.raises(ValueError, match="no cell"):
            box.select(grid)

    def test_box_between_cell_centers(self, grid: AxisProjectedGrid) -> None:
        box = BoxRegion((0.15, 0.0, 0.0), (0.35, 1.0, 0.1))
        with pytest.raises(ValueError, match="no cell"):
            box.select(grid)

    def test_values_from_another_grid(self, grid: AxisProjectedGrid) -> None:
        selection = BoxRegion((0, 0, 0), (1, 1, 1)).select(grid)
        with pytest.raises(ValueError, match="different grid"):
            selection.values(_scalar(make_grid()))

    def test_mask_region_rejects_other_grid(
        self, grid: AxisProjectedGrid
    ) -> None:
        region = MaskRegion(grid, torch.ones(16, dtype=torch.bool))
        with pytest.raises(ValueError, match="different grid"):
            region.select(make_grid())

    def test_mask_region_rejects_empty_mask(
        self, grid: AxisProjectedGrid
    ) -> None:
        with pytest.raises(ValueError, match="no cell"):
            MaskRegion(grid, torch.zeros(16, dtype=torch.bool))


class TestNumerics:
    """Boxes select by cell center; selections are stable, ordered subsets."""

    @pytest.mark.parametrize(
        ("lower", "upper", "count"),
        [
            ((0.0, 0.0, 0.0), (1.0, 1.0, 0.1), 16),
            ((0.0, 0.0, 0.0), (0.5, 1.0, 0.1), 8),
            ((0.0, 0.0, 0.0), (0.5, 0.5, 0.1), 4),
            ((0.5, 0.5, 0.0), (1.0, 1.0, 0.1), 4),
            ((0.125, 0.125, 0.05), (0.125 + 1e-9, 0.375, 0.05 + 1e-9), 2),
            ((0.0, 0.0, 0.0), (1.0, 1.0, 0.04), 0),
        ],
        ids=["all", "left-half", "quarter", "upper-right", "closed", "below"],
    )
    def test_box_selects_expected_cell_count(
        self,
        grid: AxisProjectedGrid,
        lower: tuple[float, float, float],
        upper: tuple[float, float, float],
        count: int,
    ) -> None:
        box = BoxRegion(lower, upper)
        if count == 0:
            with pytest.raises(ValueError, match="no cell"):
                box.select(grid)
        else:
            assert box.select(grid).indices.numel() == count

    def test_selected_centers_lie_in_the_box(
        self, grid: AxisProjectedGrid
    ) -> None:
        selection = BoxRegion((0.5, 0.0, 0.0), (1.0, 0.5, 0.1)).select(grid)
        centers = selection.cell_centers
        assert bool((centers[:, 0] > 0.5).all())
        assert bool((centers[:, 1] < 0.5).all())

    def test_box_cells_keep_their_full_volume(
        self, grid: AxisProjectedGrid
    ) -> None:
        selection = BoxRegion((0.0, 0.0, 0.0), (0.5, 0.5, 0.1)).select(grid)
        torch.testing.assert_close(
            selection.cell_volumes, grid.cell_volumes[selection.indices]
        )
        assert float(selection.cell_volumes.sum()) == pytest.approx(0.025)

    def test_box_boundary_on_a_center_is_included(
        self, grid: AxisProjectedGrid
    ) -> None:
        selection = BoxRegion((0.375, 0.0, 0.0), (0.625, 1.0, 0.1)).select(grid)
        assert selection.indices.numel() == 8

    def test_box_membership_is_decided_by_center_on_refined_meshes(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        selection = BoxRegion((0.0, 0.0, 0.0), (0.5, 0.5, 0.1)).select(
            cartesian_grid
        )
        x, y = (
            cartesian_grid.cell_centers[:, 0],
            cartesian_grid.cell_centers[:, 1],
        )
        expected = ((x <= 0.5) & (y <= 0.5)).nonzero(as_tuple=True)[0]
        torch.testing.assert_close(selection.indices, expected)
        assert selection.indices.numel() >= 4

    def test_box_is_a_region(self) -> None:
        assert isinstance(BoxRegion((0, 0, 0), (1, 1, 1)), IRegion)

    def test_selection_indices_follow_cell_order(
        self, grid: AxisProjectedGrid
    ) -> None:
        mask = torch.zeros(16, dtype=torch.bool)
        mask[[9, 2, 5]] = True
        selection = CellSelection(grid, mask)
        assert selection.indices.tolist() == [2, 5, 9]

    def test_selection_copies_its_mask(self, grid: AxisProjectedGrid) -> None:
        mask = torch.zeros(16, dtype=torch.bool)
        mask[3] = True
        selection = CellSelection(grid, mask)
        mask[:] = True
        assert selection.indices.tolist() == [3]
        assert int(selection.mask.sum()) == 1

    def test_selection_values_are_extracted_in_order(
        self, grid: AxisProjectedGrid
    ) -> None:
        mask = torch.zeros(16, dtype=torch.bool)
        mask[[1, 7]] = True
        values = CellSelection(grid, mask).values(_scalar(grid))
        assert values.tolist() == [1.0, 7.0]

    def test_selection_values_keep_component_axes(
        self, grid: AxisProjectedGrid
    ) -> None:
        vector = CellField.zeros(grid, dimless, (3,), name=FieldName("v"))
        selection = CellSelection(grid, torch.ones(16, dtype=torch.bool))
        assert tuple(selection.values(vector).shape) == (16, 3)

    def test_selection_values_retain_autograd(
        self, grid: AxisProjectedGrid
    ) -> None:
        data = torch.ones(16, dtype=grid.dtype, requires_grad=True)
        field = CellField(grid, data, dimless, name=FieldName("s"))
        mask = torch.zeros(16, dtype=torch.bool)
        mask[:2] = True
        CellSelection(grid, mask).values(field).sum().backward()
        assert data.grad is not None
        assert data.grad.tolist() == [1.0, 1.0] + [0.0] * 14

    def test_mask_region_returns_stored_selection(
        self, grid: AxisProjectedGrid
    ) -> None:
        mask = torch.zeros(16, dtype=torch.bool)
        mask[:4] = True
        region = MaskRegion(grid, mask)
        assert region.select(grid) is region.select(grid)
        assert region.select(grid).indices.tolist() == [0, 1, 2, 3]

    def test_mask_region_combines_with_a_box(
        self, grid: AxisProjectedGrid
    ) -> None:
        box = BoxRegion((0.0, 0.0, 0.0), (0.5, 1.0, 0.1)).select(grid)
        fluid = torch.ones(16, dtype=torch.bool)
        fluid[box.indices[0]] = False
        region = MaskRegion(grid, box.mask & fluid)
        assert region.select(grid).indices.numel() == 7
