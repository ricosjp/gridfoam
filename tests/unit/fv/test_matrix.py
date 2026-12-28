"""Finite-volume matrix algebra against a dense tensor."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from torch import Tensor

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.matrix import FvMatrix


def _sample(grid: AxisProjectedGrid) -> tuple[FvMatrix, Tensor]:
    cells = grid.num_cells
    faces = grid.num_internal_faces
    diag = grid.cell_volumes
    upper = torch.linspace(
        0.1, 0.2, faces, dtype=grid.dtype, device=grid.device
    )
    lower = torch.linspace(
        0.3, 0.4, faces, dtype=grid.dtype, device=grid.device
    )
    source = torch.zeros(cells, dtype=grid.dtype, device=grid.device)
    matrix = FvMatrix(grid, diag, upper, lower, source)
    chosen = torch.arange(min(3, cells), device=grid.device)
    matrix = matrix.with_internal_coeffs(
        chosen,
        torch.ones(chosen.shape[0], dtype=grid.dtype, device=grid.device),
    )
    unknown = grid.cell_centers[:, 0]
    return matrix, unknown


def _dense(matrix: FvMatrix) -> Tensor:
    dense = torch.diag(matrix.diag.clone())
    owner = matrix.grid.owner
    neighbour = matrix.grid.neighbour
    dense[owner, neighbour] += matrix.upper
    dense[neighbour, owner] += matrix.lower
    for entry in matrix.internal_coeffs:
        dense[entry.cells, entry.cells] += entry.coeffs
    return dense


def _product(grid: AxisProjectedGrid) -> Tensor:
    matrix, unknown = _sample(grid)
    return matrix.multiply(unknown)


class TestErrorHandling:
    """Coefficient shapes and boundary diagonals that cannot be added."""

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
    def test_isolated_reference_rejects_nonfinite_source_or_tolerance(
        self, cartesian_grid: AxisProjectedGrid, bad: float
    ) -> None:
        matrix = FvMatrix.zeros(cartesian_grid, ())
        with pytest.raises(ValueError, match="non-finite"):
            matrix.with_reference(0, 3.0, source_tolerance=bad)
        source = torch.zeros_like(matrix.source)
        source[0] = bad
        with pytest.raises(ValueError, match="non-finite"):
            matrix.add_source(source).with_reference(0, 3.0)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
    def test_nonfinite_gauge_in_batch_is_rejected(
        self, cartesian_grid: AxisProjectedGrid, bad: float
    ) -> None:
        matrix, _ = _sample(cartesian_grid)
        with pytest.raises(ValueError, match="non-finite reference"):
            matrix.with_reference(
                torch.tensor([0, 1]), matrix.diag.new_tensor([0.0, bad])
            )

    def test_sp_short_coefficient_raises(self, grid: AxisProjectedGrid) -> None:
        matrix = FvMatrix.zeros(grid, ())
        coeff = torch.ones(grid.num_cells - 1)
        with pytest.raises(ValueError, match="one value per cell"):
            matrix.sp(coeff)

    def test_susp_mismatched_unknown_raises(
        self, grid: AxisProjectedGrid
    ) -> None:
        matrix = FvMatrix.zeros(grid, ())
        coeff = torch.ones(grid.num_cells, dtype=grid.dtype)
        unknown = torch.ones(grid.num_cells, 2, dtype=grid.dtype)
        with pytest.raises(ValueError, match="SuSp unknown shape"):
            matrix.susp(coeff, unknown)

    def test_adding_different_internal_coeff_cells_raises(
        self, grid: AxisProjectedGrid
    ) -> None:
        left = FvMatrix.zeros(grid, ()).with_internal_coeffs(
            torch.tensor([0], device=grid.device),
            torch.ones(1, dtype=grid.dtype, device=grid.device),
        )
        right = FvMatrix.zeros(grid, ()).with_internal_coeffs(
            torch.tensor([1], device=grid.device),
            torch.ones(1, dtype=grid.dtype, device=grid.device),
        )
        with pytest.raises(ValueError, match="internal_coeffs cells"):
            _ = left + right


class TestNumerics:
    """``A x``, sources and reference cells against dense algebra."""

    def test_equivalent_equations_keep_the_regional_stopping_rule(
        self, grid: AxisProjectedGrid
    ) -> None:
        matrix, _ = _sample(grid)
        regional = replace(matrix, residual_regions=grid.components)
        zero = FvMatrix.zeros(grid, ())
        fixed = regional.with_fixed_values(
            grid.components.first, matrix.source[grid.components.first]
        )
        for equation in (
            zero + regional,
            regional - zero,
            -regional,
            2.0 * regional,
            regional.transpose(),
            fixed,
        ):
            assert equation.residual_regions is grid.components

    def test_add_and_subtract_preserve_the_whole_equation(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        matrix, unknown = _sample(cartesian_grid)
        other = (matrix * 2.0).add_source(unknown)
        left = matrix.residual(unknown)
        right = other.residual(unknown)
        torch.testing.assert_close(
            (matrix + other).residual(unknown), left + right
        )
        torch.testing.assert_close(
            (matrix - other).residual(unknown), left - right
        )

    def test_product_and_residual_match_dense_matrix(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        matrix, unknown = _sample(cartesian_grid)
        dense = _dense(matrix) @ unknown
        torch.testing.assert_close(matrix.multiply(unknown), dense)
        torch.testing.assert_close(
            matrix.residual(unknown), matrix.source - dense
        )

    def test_transpose_product_matches_dense_transpose(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        matrix, unknown = _sample(cartesian_grid)
        torch.testing.assert_close(
            matrix.transpose().multiply(unknown), _dense(matrix).T @ unknown
        )

    def test_susp_puts_positive_coeff_implicit_and_negative_explicit(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        grid = cartesian_grid
        ones = torch.ones(grid.num_cells, dtype=grid.dtype, device=grid.device)
        implicit = FvMatrix.zeros(grid, ()).sp(ones)
        torch.testing.assert_close(implicit.A(), ones)
        coeff = torch.zeros(
            grid.num_cells, dtype=grid.dtype, device=grid.device
        )
        coeff[0] = 1.0
        coeff[1] = -2.0
        unknown = torch.arange(
            grid.num_cells, dtype=grid.dtype, device=grid.device
        )
        mixed = FvMatrix.zeros(grid, ()).susp(coeff, unknown)
        volume = grid.cell_volumes
        torch.testing.assert_close(mixed.diag[0], volume[0])
        torch.testing.assert_close(
            mixed.diag[1], torch.zeros((), dtype=grid.dtype)
        )
        torch.testing.assert_close(
            mixed.source[1], 2.0 * volume[1] * unknown[1]
        )

    def test_references_replace_only_isolated_rows(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        matrix = FvMatrix.zeros(cartesian_grid, ())
        matrix.diag[0] = 2.0
        matrix.source[:2] = matrix.source.new_tensor([5.0, 1e-12])
        pinned = matrix.with_reference(
            torch.tensor([0, 1]),
            matrix.source.new_tensor([3.0, 4.0]),
            source_tolerance=1e-10,
        )
        assert pinned.diag[:2].tolist() == [4.0, 1.0]
        assert pinned.source[:2].tolist() == [11.0, 4.0]
        assert matrix.diag[:2].tolist() == [2.0, 0.0]

    def test_reference_doubles_chosen_diagonal_and_sets_source(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        grid = cartesian_grid
        ones = torch.ones(grid.num_cells, dtype=grid.dtype, device=grid.device)
        pinned = FvMatrix.zeros(grid, ()).sp(ones).with_reference(1, 3.0)
        torch.testing.assert_close(pinned.diag[1], 2.0 * grid.cell_volumes[1])
        torch.testing.assert_close(pinned.source[1], 3.0 * grid.cell_volumes[1])

    def test_nonpositive_relaxation_leaves_diagonal_unchanged(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        grid = cartesian_grid
        ones = torch.ones(grid.num_cells, dtype=grid.dtype, device=grid.device)
        matrix = FvMatrix.zeros(grid, ()).sp(ones)
        relaxed = matrix.relaxed(0.0, ones)
        torch.testing.assert_close(relaxed.diag, matrix.diag)

    @pytest.mark.gpu
    def test_product_matches_cuda(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        assert_matches_cuda(_product, cartesian_grid)
