"""Nearest-cell transfer of cell fields onto another grid."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.fields import linear_scalar_field
from tests.helpers.grids import make_grid, refined_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import DirichletBC
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.transfer import (
    CellFieldTransfer,
    transfer_cell_fields,
)
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless


class _EmptyGrid:
    """Stand-in with no cells, enough to hit the nonempty check."""

    num_cells = 0


def _shifted_values(
    source: AxisProjectedGrid, target: AxisProjectedGrid
) -> Tensor:
    data = source.cell_centers[:, 0]
    field = CellField.uniform(source, 0.0, dimless).with_data(data)
    return CellFieldTransfer(source, target).map(field).data


class TestErrorHandling:
    """Empty sources, foreign fields and face-wise conditions."""

    @pytest.mark.untyped_input
    def test_empty_source_raises(self) -> None:
        with pytest.raises(ValueError, match="nonempty source"):
            CellFieldTransfer(_EmptyGrid(), _EmptyGrid())  # type: ignore[arg-type]

    def test_field_not_on_source_grid_raises(self) -> None:
        source = make_grid()
        target = refined_grid()
        field = CellField.uniform(target, 1.0, dimless)
        with pytest.raises(ValueError, match="not on the source grid"):
            CellFieldTransfer(source, target).map(field)

    def test_facewise_conditions_without_replacement_raise(self) -> None:
        grid = make_grid()
        field = linear_scalar_field(grid)
        with pytest.raises(ValueError, match="face-wise"):
            CellFieldTransfer(grid, grid).map(field)


class TestNumerics:
    """Constant fields stay constant; nearest centers match a dense search."""

    def test_same_grid_preserves_cell_values(self) -> None:
        grid = make_grid()
        data = grid.cell_centers[:, 0]
        field = CellField.uniform(grid, 0.0, dimless).with_data(data)
        mapped = CellFieldTransfer(grid, grid).map(field)
        torch.testing.assert_close(mapped.data, data)
        assert mapped.prev_iter is None
        assert mapped.old_time is None

    def test_constant_field_is_preserved_on_a_finer_grid(self) -> None:
        source = make_grid()
        target = refined_grid()
        field = CellField.uniform(source, 4.0, dimless, name=field_name("c"))
        mapped = transfer_cell_fields({field.name: field}, target)
        torch.testing.assert_close(
            mapped[field.name].data,
            torch.full_like(mapped[field.name].data, 4.0),
        )

    def test_nearest_cell_matches_a_dense_search(self) -> None:
        source = make_grid()
        target = make_grid(lower=(0.1, 0.0, 0.0), upper=(1.1, 1.0, 0.1))
        mapped = _shifted_values(source, target)
        distance = torch.cdist(target.cell_centers, source.cell_centers)
        expected = source.cell_centers[:, 0][distance.argmin(dim=1)]
        torch.testing.assert_close(mapped, expected)

    def test_replacement_conditions_are_attached_and_values_kept(self) -> None:
        grid = make_grid()
        field = linear_scalar_field(grid)
        conditions = {
            name: DirichletBC(torch.zeros((), dtype=grid.dtype))
            for name in grid.patches
        }
        mapped = CellFieldTransfer(grid, grid).map(
            field, boundary_conditions=conditions
        )
        assert mapped.boundary is not None
        torch.testing.assert_close(mapped.data, field.data)

    @pytest.mark.gpu
    def test_nearest_cell_matches_cuda(self) -> None:
        source = make_grid()
        target = make_grid(lower=(0.1, 0.0, 0.0), upper=(1.1, 1.0, 0.1))
        assert_matches_cuda(_shifted_values, source, target)
