"""PyAMG Ruge-Stuben solver on one scalar LDU system."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from tests.helpers.matrices import dense_ldu, five_point_matrix
from torch import Tensor

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.pyamg import PyamgSolver
from gridfoam.meta.config.fvsolution import PyamgSolverConfig
from gridfoam.meta.enums import NormType, SolverGradMode, SolverType


def _config(**entry: object) -> PyamgSolverConfig:
    base: dict[str, object] = {"tolerance": 1e-12, "maxIter": 100}
    base.update(entry)
    return PyamgSolverConfig.model_validate(base)


class TestNumerics:
    @pytest.mark.parametrize("resolution", [(4, 4, 1), (8, 8, 1)])
    def test_matches_dense_solve(
        self, resolution: tuple[int, int, int]
    ) -> None:
        matrix = five_point_matrix(make_grid(resolution), diagonal_shift=0.5)
        system = LduSystem.from_matrix(matrix)
        psi, performance = PyamgSolver(_config()).solve_system(
            system, torch.zeros_like(matrix.source), matrix.source, matrix
        )
        expected = torch.linalg.solve(dense_ldu(system), matrix.source)
        torch.testing.assert_close(psi, expected, rtol=1e-8, atol=1e-8)
        assert psi.dtype == matrix.source.dtype
        assert performance.solver == SolverType.PYAMG.value
        assert performance.n_iterations > 0
        assert performance.converged

    @pytest.mark.parametrize("norm", list(NormType))
    def test_every_norm_type_reduces_residual(self, norm: NormType) -> None:
        matrix = five_point_matrix(make_grid(), diagonal_shift=0.5)
        system = LduSystem.from_matrix(matrix)
        _, performance = PyamgSolver(_config(normType=norm)).solve_system(
            system, torch.zeros_like(matrix.source), matrix.source, matrix
        )
        assert performance.final_residual < performance.initial_residual

    def test_exact_guess_returns_without_iterating(self) -> None:
        matrix = five_point_matrix(make_grid(), diagonal_shift=0.5)
        system = LduSystem.from_matrix(matrix)
        exact = torch.linalg.solve(dense_ldu(system), matrix.source)
        psi, performance = PyamgSolver(_config(tolerance=1e-8)).solve_system(
            system, exact, matrix.source, matrix
        )
        assert performance.n_iterations == 0
        torch.testing.assert_close(psi, exact)


class TestErrorHandling:
    def test_rejects_unrolled_gradient(self) -> None:
        matrix = five_point_matrix(make_grid(), diagonal_shift=0.5)
        system = LduSystem.from_matrix(matrix)
        with pytest.raises(RuntimeError, match="unrolling"):
            PyamgSolver(_config()).solve_system(
                system,
                torch.zeros_like(matrix.source),
                matrix.source,
                matrix,
                SolverGradMode.UNROLLED,
            )


def _pyamg(grid: AxisProjectedGrid) -> Tensor:
    psi, _ = PyamgSolver(_config()).solve(
        five_point_matrix(grid, diagonal_shift=0.5)
    )
    return psi


@pytest.mark.gpu
def test_pyamg_matches_cuda() -> None:
    """PyAMG runs on the host for both devices; only the copy differs."""
    assert_matches_cuda(_pyamg, make_grid())
