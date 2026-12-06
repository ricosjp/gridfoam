"""Relaxation lookup, term weights and a relaxed linear solve."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from torch import Tensor

from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.equation.context import SolvePass
from gridfoam.equation.solve import (
    find_relaxation_factor,
    solve_relaxed,
    weighted_sum,
)
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config.fvsolution import FvSolutionConfig
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import field_name
from gridfoam.meta.term_names import TermName
from gridfoam.utils.dimensions import dimless


def _provider() -> SolverProvider:
    config = FvSolutionConfig.model_validate(
        {
            "solvers": {
                "T": {
                    "solver": "PCG",
                    "preconditioner": "none",
                    "tolerance": 1e-14,
                    "relTol": 0.0,
                }
            }
        }
    )
    return SolverProvider(config)


def _weighted_diagonal(grid: AxisProjectedGrid) -> Tensor:
    ones = torch.ones(grid.num_cells, dtype=grid.dtype, device=grid.device)
    left = FvMatrix.zeros(grid, ()).sp(ones)
    right = FvMatrix.zeros(grid, ()).sp(3.0 * ones)
    weight = torch.tensor(0.5, dtype=grid.dtype, device=grid.device)
    total = weighted_sum(
        EquationName.TEMPERATURE,
        {TermName("ddt(T)"): left, TermName("laplacian(T)"): right},
        {(EquationName.TEMPERATURE, TermName("ddt(T)")): weight},
    )
    return total.diag


def _old(grid: AxisProjectedGrid) -> Tensor:
    return torch.linspace(
        0.5, 1.5, grid.num_cells, dtype=grid.dtype, device=grid.device
    )


def _solved(
    grid: AxisProjectedGrid, fixed: tuple[Tensor, Tensor] | None = None
) -> Tensor:
    """Solve ``T = old`` cell by cell, with ``fixed`` cells imposed."""
    ones = torch.ones(grid.num_cells, dtype=grid.dtype, device=grid.device)
    matrix = FvMatrix.zeros(grid, ()).sp(ones)
    matrix = matrix.add_source(grid.cell_volumes * _old(grid))
    field = CellField.zeros(grid, dimless, name=field_name("T"))
    solved, _performance = solve_relaxed(
        matrix, field, _provider(), SolvePass(), fixed=fixed
    )
    return solved.data


class TestErrorHandling:
    """An equation with no terms cannot be summed."""

    def test_weighted_sum_of_empty_equation_raises(self) -> None:
        with pytest.raises(ValueError, match="no terms"):
            weighted_sum(EquationName.TEMPERATURE, {}, {})


class TestNumerics:
    """Lookup keys and the weighted diagonal of ``fvm::Sp``."""

    @pytest.mark.parametrize(
        ("name", "final", "expected"),
        [
            ("T", False, 0.7),
            ("T", True, 0.9),
            ("U", False, None),
            (None, True, 0.4),
        ],
    )
    def test_relaxation_factor_lookup_by_name_and_final(
        self, name: str | None, final: bool, expected: float | None
    ) -> None:
        """A final solve reads only ``<name>Final``; no name means ``field``."""
        table = {"T": 0.7, "TFinal": 0.9, "fieldFinal": 0.4}
        assert find_relaxation_factor(table, name, final=final) == expected

    def test_unbound_terms_keep_unit_weight(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        volume = cartesian_grid.cell_volumes
        expected = volume * (0.5 * 1.0 + 3.0)
        torch.testing.assert_close(_weighted_diagonal(cartesian_grid), expected)

    def test_diagonal_solve_returns_source_over_volume(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        torch.testing.assert_close(
            _solved(cartesian_grid), _old(cartesian_grid)
        )

    def test_fixed_cells_keep_their_values(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        cells = torch.tensor([0, 7], device=cartesian_grid.device)
        values = torch.tensor(
            [7.0, 9.0],
            dtype=cartesian_grid.dtype,
            device=cartesian_grid.device,
        )
        expected = _old(cartesian_grid).index_put((cells,), values)
        torch.testing.assert_close(
            _solved(cartesian_grid, (cells, values)), expected
        )

    @pytest.mark.gpu
    def test_weighted_diagonal_matches_cuda(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        assert_matches_cuda(_weighted_diagonal, cartesian_grid)

    @pytest.mark.gpu
    def test_diagonal_solve_matches_cuda(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        assert_matches_cuda(_solved, cartesian_grid)
