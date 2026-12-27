"""Cell-field construction, history hooks and arithmetic."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.fields import is_empty_patch, uniform_patches
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import DirichletBC, ZeroGradientBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.boundary import require_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless


def _uniform(grid: AxisProjectedGrid, value: float) -> CellField:
    """Corrected scalar that holds ``value`` in every cell."""
    data = torch.full(
        (grid.num_cells,), value, dtype=grid.dtype, device=grid.device
    )
    field = CellField(grid, data, dimless, name=field_name("c"))
    sample = torch.tensor(value, dtype=grid.dtype, device=grid.device)
    patches = uniform_patches(grid, DirichletBC(sample))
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

    def test_wrong_cell_count_raises(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        data = torch.zeros(
            cartesian_grid.num_cells + 1, dtype=cartesian_grid.dtype
        )
        with pytest.raises(ValueError, match="expected"):
            CellField(cartesian_grid, data, dimless)

    def test_on_grid_with_different_cell_count_raises(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = CellField.zeros(cartesian_grid, dimless)
        other = make_grid((5, 4, 1))
        with pytest.raises(ValueError, match="same number of cells"):
            field.on_grid(other)

    def test_relax_without_stored_iteration_raises(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = CellField.zeros(cartesian_grid, dimless, name=field_name("c"))
        with pytest.raises(
            ValueError,
            match="c has no previous iteration; call store_prev_iter",
        ):
            field.relax(0.5)

    def test_relax_requires_previous_boundary_values(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = _uniform(cartesian_grid, 3.0)
        stored = field.with_data(field.data).store_prev_iter()
        with pytest.raises(
            ValueError, match="c previous iteration has no boundary"
        ):
            correct_boundary(stored).relax(0.5)

    @pytest.mark.untyped_input
    def test_product_with_nonscalar_tensor_raises(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = CellField.zeros(cartesian_grid, dimless)
        with pytest.raises(ValueError, match="scalar tensor"):
            _ = field * torch.ones(2)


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

    def test_cellwise_arithmetic_matches_closed_form(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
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

    def test_detach_keeps_history_and_cuts_gradients(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        grid = cartesian_grid
        data = torch.ones(
            grid.num_cells,
            dtype=grid.dtype,
            device=grid.device,
            requires_grad=True,
        )
        field = CellField(grid, data, dimless).with_boundary_conditions(
            uniform_patches(grid, ZeroGradientBC())
        )
        field = correct_boundary(field).store_old_time(0.1).store_prev_iter()
        current = correct_boundary(field.with_data(3 * data))
        detached = current.detach()
        assert detached.delta_t0 == 0.1
        for original, copy in (
            (current, detached),
            (current.old_time, detached.old_time),
            (current.prev_iter, detached.prev_iter),
        ):
            assert original is not None and copy is not None
            for before, after in (
                (original.data, copy.data),
                (
                    require_boundary(original).psi.domain,
                    require_boundary(copy).psi.domain,
                ),
            ):
                torch.testing.assert_close(after, before)
                assert before.requires_grad
                assert not after.requires_grad

    @pytest.mark.parametrize("fixed", [True, False])
    def test_relax_only_blends_assignable_faces(self, fixed: bool) -> None:
        cartesian_grid = make_grid((1, 1, 1))
        field = _uniform(cartesian_grid, 2.0).store_prev_iter()
        updated = field.with_data(field.data + 4.0)
        condition = (
            DirichletBC(field.data.new_tensor(6.0))
            if fixed
            else ZeroGradientBC()
        )
        current = correct_boundary(
            updated.with_boundary_conditions(
                uniform_patches(cartesian_grid, condition)
            )
        )
        relaxed = current.relax(0.25)
        torch.testing.assert_close(
            relaxed.data, torch.full_like(field.data, 3.0)
        )
        psi = require_boundary(relaxed).psi
        for name, sides in cartesian_grid.patches.items():
            imposed = fixed and not is_empty_patch(cartesian_grid, name)
            for side in sides:
                faces = psi.on_patch(side)
                expected = torch.full_like(faces, 6.0 if imposed else 3.0)
                torch.testing.assert_close(faces, expected)

    def test_on_grid_keeps_old_time_and_drops_prev_iter(self) -> None:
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
