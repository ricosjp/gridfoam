"""Cell-field construction, history hooks and arithmetic."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless


def _uniform(grid: AxisProjectedGrid, value: float) -> CellField:
    """Corrected scalar that holds ``value`` in every cell."""
    data = torch.full(
        (grid.num_cells,), value, dtype=grid.dtype, device=grid.device
    )
    field = CellField(grid, data, dimless, name=field_name("c"))
    sample = torch.tensor(value, dtype=grid.dtype, device=grid.device)
    patches: dict[PatchName, DirichletBC | EmptyBC] = {}
    for name, blocks in grid.patches.items():
        if not blocks:
            continue
        if all(block.Sf.abs().sum() == 0 for block in blocks):
            patches[name] = EmptyBC()
        else:
            patches[name] = DirichletBC(sample)
    return correct_boundary(field.with_boundary_conditions(patches))


def _sum(grid: AxisProjectedGrid) -> Tensor:
    return (_uniform(grid, 1.0) + _uniform(grid, 2.0)).data


def _relaxed(grid: AxisProjectedGrid) -> Tensor:
    zeros = CellField.zeros(grid, dimless, name=field_name("c"))
    stored = zeros.store_prev_iter()
    updated = stored.with_data(
        torch.full((grid.num_cells,), 4.0, dtype=grid.dtype, device=grid.device)
    )
    return updated.relax(0.5).data


class TestErrorHandling:
    """Rejected shapes, grids and iteration state."""

    def test_cell_count_must_match_the_grid(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        data = torch.zeros(
            cartesian_grid.num_cells + 1, dtype=cartesian_grid.dtype
        )
        with pytest.raises(ValueError, match="expected"):
            CellField(cartesian_grid, data, dimless)

    def test_on_grid_rejects_a_different_cell_count(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = CellField.zeros(cartesian_grid, dimless)
        other = make_grid((5, 4, 1))
        with pytest.raises(ValueError, match="same number of cells"):
            field.on_grid(other)

    def test_relax_requires_a_stored_iteration(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = CellField.zeros(cartesian_grid, dimless, name=field_name("c"))
        with pytest.raises(ValueError, match="store_prev_iter"):
            field.relax(0.5)

    @pytest.mark.untyped_input
    def test_product_rejects_a_nonscalar_tensor(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = CellField.zeros(cartesian_grid, dimless)
        with pytest.raises(ValueError, match="scalar tensor"):
            _ = field * torch.ones(2)

    def test_boundary_names_must_match_the_grid(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = CellField.zeros(cartesian_grid, dimless)
        with pytest.raises(ValueError, match="boundary patches"):
            field.with_boundary_conditions(
                {"missing": DirichletBC(torch.zeros(()))}
            )


class TestNumerics:
    """Arithmetic and relaxation against closed-form values."""

    def test_uniform_and_zeros_fill_every_cell(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        grid = cartesian_grid
        filled = CellField.uniform(grid, 7.0, dimless)
        zeros = CellField.zeros(grid, dimless, (3,))
        seven = torch.full((grid.num_cells,), 7.0, dtype=grid.dtype)
        torch.testing.assert_close(filled.data, seven)
        torch.testing.assert_close(zeros.data, torch.zeros_like(zeros.data))
        assert zeros.component_shape == (3,)
        assert not zeros.is_scalar

    def test_field_arithmetic(self, cartesian_grid: AxisProjectedGrid) -> None:
        total = _uniform(cartesian_grid, 1.0) + _uniform(cartesian_grid, 2.0)
        difference = _uniform(cartesian_grid, 2.0) - _uniform(
            cartesian_grid, 1.0
        )
        product = _uniform(cartesian_grid, 2.0) * _uniform(cartesian_grid, 3.0)
        negated = -_uniform(cartesian_grid, 4.0)
        three = torch.full_like(total.data, 3.0)
        torch.testing.assert_close(total.data, three)
        torch.testing.assert_close(difference.data, torch.ones_like(total.data))
        torch.testing.assert_close(
            product.data, torch.full_like(total.data, 6.0)
        )
        torch.testing.assert_close(
            negated.data, torch.full_like(total.data, -4.0)
        )
        assert total.calculated

    def test_relax_blends_with_the_previous_iteration(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        relaxed = _relaxed(cartesian_grid)
        torch.testing.assert_close(relaxed, torch.full_like(relaxed, 2.0))

    def test_on_grid_moves_history_and_drops_prev_iter(self) -> None:
        grid = make_grid()
        other = make_grid()
        field = _uniform(grid, 3.0).store_old_time(0.2).store_prev_iter()
        moved = field.on_grid(other)
        assert moved.grid is other
        assert moved.prev_iter is None
        moved_old = moved.old_time
        field_old = field.old_time
        assert moved_old is not None
        assert field_old is not None
        torch.testing.assert_close(moved.data, field.data)
        torch.testing.assert_close(moved_old.data, field_old.data)

    def test_as_calculated_keeps_the_supplied_face_value(self) -> None:
        grid = make_grid()
        base = CellField.zeros(grid, dimless, name=field_name("c"))
        psi = FaceField.filled(grid, dimless, 5.0)
        derived = base.as_calculated(base.data + 5.0, psi, dimless)
        torch.testing.assert_close(
            derived.boundary.values.psi.domain,  # type: ignore[union-attr]
            torch.full_like(psi.domain, 5.0),
        )

    @pytest.mark.gpu
    def test_field_arithmetic_matches_cuda(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        assert_matches_cuda(_sum, cartesian_grid)

    @pytest.mark.gpu
    def test_relax_matches_cuda(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        assert_matches_cuda(_relaxed, cartesian_grid)
