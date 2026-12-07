"""LDU addressing, products and component extraction."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from tests.helpers.matrices import five_point_matrix
from torch import Tensor

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.linalg.ldu import (
    GridFaceOrder,
    LduGraph,
    LduSystem,
    scalar_source,
)


class TestNumerics:
    @pytest.mark.parametrize("skew", [0.0, 0.3])
    def test_amul_matches_fv_matrix_product(self, skew: float) -> None:
        grid = make_grid()
        matrix = five_point_matrix(grid, skew=skew)
        psi = torch.linspace(-1.0, 2.0, grid.num_cells, dtype=grid.dtype)
        system = LduSystem.from_matrix(matrix)
        torch.testing.assert_close(system.amul(psi), matrix.multiply(psi))

    @pytest.mark.parametrize("skew", [0.0, 0.3])
    def test_tmul_is_adjoint_of_amul(self, skew: float) -> None:
        grid = make_grid()
        system = LduSystem.from_matrix(five_point_matrix(grid, skew=skew))
        generator = torch.Generator().manual_seed(0)
        x = torch.rand(grid.num_cells, generator=generator, dtype=grid.dtype)
        y = torch.rand(grid.num_cells, generator=generator, dtype=grid.dtype)
        torch.testing.assert_close(
            torch.dot(system.amul(x), y), torch.dot(x, system.tmul(y))
        )

    def test_transposed_amul_equals_tmul(self) -> None:
        grid = make_grid()
        system = LduSystem.from_matrix(five_point_matrix(grid, skew=0.4))
        psi = grid.cell_centers[:, 1] ** 2
        torch.testing.assert_close(
            system.transposed().amul(psi), system.tmul(psi)
        )

    def test_sum_a_equals_product_with_ones(self) -> None:
        grid = make_grid()
        system = LduSystem.from_matrix(five_point_matrix(grid, skew=0.2))
        ones = torch.ones(grid.num_cells, dtype=grid.dtype)
        torch.testing.assert_close(system.sum_a(), system.amul(ones))

    def test_fine_graph_is_grouped_by_lower_cell(self) -> None:
        grid = make_grid()
        system = LduSystem.from_matrix(five_point_matrix(grid))
        assert bool((system.lower_addr < system.upper_addr).all())
        assert bool((system.lower_addr.diff() >= 0).all())
        assert system.n_cells == grid.num_cells
        assert system.n_faces == grid.internal.num_single_faces

    def test_from_couplings_sorts_unordered_faces(self) -> None:
        diag = torch.tensor([4.0, 5.0, 6.0], dtype=torch.float64)
        lower_addr = torch.tensor([1, 0])
        upper_addr = torch.tensor([2, 1])
        upper = torch.tensor([-1.0, -2.0], dtype=torch.float64)
        lower = torch.tensor([-3.0, -4.0], dtype=torch.float64)
        system = LduSystem.from_couplings(
            diag, lower_addr, upper_addr, upper, lower
        )
        assert system.lower_addr.tolist() == [0, 1]
        assert system.upper_addr.tolist() == [1, 2]
        dense = torch.tensor(
            [[4.0, -2.0, 0.0], [-4.0, 5.0, -1.0], [0.0, -3.0, 6.0]],
            dtype=torch.float64,
        )
        psi = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
        torch.testing.assert_close(system.amul(psi), dense @ psi)
        torch.testing.assert_close(system.tmul(psi), dense.T @ psi)

    def test_system_without_faces_is_diagonal(self) -> None:
        empty = torch.empty(0, dtype=torch.int64)
        values = torch.empty(0, dtype=torch.float64)
        diag = torch.tensor([2.0, 4.0], dtype=torch.float64)
        system = LduSystem.from_couplings(diag, empty, empty, values, values)
        psi = torch.tensor([3.0, -1.0], dtype=torch.float64)
        expected = torch.tensor([6.0, -4.0], dtype=torch.float64)
        torch.testing.assert_close(system.amul(psi), expected)
        torch.testing.assert_close(system.tmul(psi), expected)
        torch.testing.assert_close(system.sum_a(), diag)

    def test_shared_internal_coeffs_add_to_diagonal(self) -> None:
        grid = make_grid()
        matrix = five_point_matrix(grid)
        cells = torch.tensor([0, 0, 5])
        coeffs = torch.tensor([1.0, 2.0, 0.5], dtype=grid.dtype)
        system = LduSystem.from_matrix(
            matrix.with_internal_coeffs(cells, coeffs)
        )
        expected = matrix.diag.clone()
        expected[0] += 3.0
        expected[5] += 0.5
        torch.testing.assert_close(system.diag, expected)

    @pytest.mark.parametrize("component", [0, 1, 2])
    def test_component_internal_coeffs_select_column(
        self, component: int
    ) -> None:
        grid = make_grid()
        matrix = five_point_matrix(grid, shape=(3,))
        coeffs = torch.tensor([[1.0, 2.0, 3.0]], dtype=grid.dtype)
        system = LduSystem.from_matrix(
            matrix.with_internal_coeffs(torch.tensor([4]), coeffs),
            (component,),
        )
        assert system.diag[4] == matrix.diag[4] + component + 1.0

    @pytest.mark.parametrize("component", [0, 2])
    def test_scalar_source_selects_contiguous_column(
        self, component: int
    ) -> None:
        grid = make_grid()
        matrix = five_point_matrix(grid, shape=(3,))
        source = scalar_source(matrix, (component,))
        assert source.is_contiguous()
        torch.testing.assert_close(source, matrix.source[:, component])

    def test_scalar_source_of_scalar_field_is_source(self) -> None:
        matrix = five_point_matrix(make_grid())
        assert scalar_source(matrix) is matrix.source

    def test_without_grad_detaches_coefficients(self) -> None:
        matrix = five_point_matrix(make_grid())
        diag = matrix.diag.clone().requires_grad_(True)
        system = LduSystem.from_matrix(replace(matrix, diag=diag))
        detached = system.without_grad()
        assert system.diag.requires_grad
        assert not detached.diag.requires_grad
        assert detached.graph is system.graph
        torch.testing.assert_close(detached.diag, diag.detach())

    def test_grid_face_order_orient_swaps_then_reorders(self) -> None:
        graph = LduGraph(torch.tensor([0, 1]), torch.tensor([2, 2]))
        order = GridFaceOrder(
            torch.tensor([True, False]), torch.tensor([1, 0]), graph
        )
        upper = torch.tensor([1.0, 2.0])
        lower = torch.tensor([3.0, 4.0])
        oriented_upper, oriented_lower = order.orient(upper, lower)
        assert oriented_upper.tolist() == [2.0, 3.0]
        assert oriented_lower.tolist() == [4.0, 1.0]
        assert order.reorder(torch.tensor([5.0, 6.0])).tolist() == [6.0, 5.0]

    def test_grid_face_order_for_grid_is_cached(self) -> None:
        grid = make_grid()
        first = GridFaceOrder.for_grid(grid)
        assert GridFaceOrder.for_grid(grid) is first


class TestErrorHandling:
    def test_component_coeffs_without_component_raise(self) -> None:
        grid = make_grid()
        matrix = five_point_matrix(grid, shape=(3,))
        coeffs = torch.ones((1, 3), dtype=grid.dtype)
        with pytest.raises(ValueError, match="need a component"):
            LduSystem.from_matrix(
                matrix.with_internal_coeffs(torch.tensor([0]), coeffs)
            )


class TestCsrProduct:
    """The CSR product used without autograd equals the scatter form."""

    @staticmethod
    def _system_with_isolated_cells() -> LduSystem:
        """Unordered couplings; cell 5 has no face."""
        generator = torch.Generator().manual_seed(1)
        lower_addr = torch.tensor([2, 0, 1, 0, 3])
        upper_addr = torch.tensor([3, 1, 2, 2, 4])
        return LduSystem.from_couplings(
            torch.rand(6, generator=generator, dtype=torch.float64) + 4.0,
            lower_addr,
            upper_addr,
            -torch.rand(5, generator=generator, dtype=torch.float64),
            -torch.rand(5, generator=generator, dtype=torch.float64),
        )

    @staticmethod
    def _scatter_products(
        system: LduSystem, psi: Tensor
    ) -> tuple[Tensor, Tensor]:
        """``amul`` and ``tmul`` through the differentiable scatter form."""
        tracked = psi.clone().requires_grad_()
        return system.amul(tracked).detach(), system.tmul(tracked).detach()

    @pytest.mark.parametrize("skew", [0.0, 0.3])
    def test_grid_system(self, skew: float) -> None:
        grid = make_grid()
        system = LduSystem.from_matrix(five_point_matrix(grid, skew=skew))
        psi = torch.linspace(-1.0, 2.0, grid.num_cells, dtype=grid.dtype)
        amul, tmul = self._scatter_products(system, psi)
        torch.testing.assert_close(system.amul(psi), amul)
        torch.testing.assert_close(system.tmul(psi), tmul)

    def test_trailing_cells_without_faces(self) -> None:
        """Rows past the last addressed cell are empty CSR rows."""
        system = self._system_with_isolated_cells()
        psi = torch.arange(1.0, 7.0, dtype=torch.float64)
        amul, tmul = self._scatter_products(system, psi)
        torch.testing.assert_close(system.amul(psi), amul)
        torch.testing.assert_close(system.tmul(psi), tmul)
        torch.testing.assert_close(system.amul(psi)[5], system.diag[5] * 6.0)

    def test_coefficient_gradients_keep_the_scatter_form(self) -> None:
        """``d(1^T A psi)/d upper = psi[upper_addr]``, as with index_add."""
        base = self._system_with_isolated_cells()
        upper = base.upper.clone().requires_grad_()
        system = replace(base, upper=upper)
        psi = torch.arange(1.0, 7.0, dtype=torch.float64)
        system.amul(psi).sum().backward()
        assert upper.grad is not None
        torch.testing.assert_close(upper.grad, psi[system.upper_addr])


def _products(grid: AxisProjectedGrid, psi: Tensor) -> tuple[Tensor, ...]:
    system = LduSystem.from_matrix(five_point_matrix(grid, skew=0.3))
    return system.amul(psi), system.tmul(psi), system.sum_a()


@pytest.mark.gpu
def test_products_match_cuda() -> None:
    grid = make_grid()
    psi = torch.linspace(0.0, 1.0, grid.num_cells, dtype=grid.dtype)
    assert_matches_cuda(_products, grid, psi)
