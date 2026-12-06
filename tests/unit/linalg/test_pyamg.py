"""PyAMG Ruge-Stuben solver on one scalar LDU system."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.pyamg import PyamgSolver
from gridfoam.meta.config.fvsolution import PyamgSolverConfig
from gridfoam.meta.enums import NormType, SolverGradMode, SolverType


def _matrix(grid: AxisProjectedGrid) -> FvMatrix:
    """Symmetric, diagonally dominant five-point operator on ``grid``."""
    internal = grid.internal
    opts = {"dtype": grid.dtype, "device": grid.device}
    ones = torch.ones(internal.num_single_faces, **opts)
    degree = (
        torch.zeros(grid.num_cells, **opts)
        .index_add(0, internal.owner_s, ones)
        .index_add(0, internal.neighbour_s, ones)
    )
    off = torch.zeros(grid.num_internal_faces, **opts)
    off[internal.single_idx] = -1.0
    source = torch.sin(3.0 * grid.cell_centers[:, 0]) + 0.5
    return FvMatrix(grid, degree + 0.5, off, off.clone(), source)


def _dense(system: LduSystem) -> Tensor:
    dense = torch.diag(system.diag)
    dense[system.upper_addr, system.lower_addr] += system.lower
    dense[system.lower_addr, system.upper_addr] += system.upper
    return dense


def _config(**entry: object) -> PyamgSolverConfig:
    base: dict[str, object] = {"tolerance": 1e-12, "maxIter": 100}
    base.update(entry)
    return PyamgSolverConfig.model_validate(base)


class TestNumerics:
    @pytest.mark.parametrize("resolution", [(4, 4, 1), (8, 8, 1)])
    def test_matches_dense_solve(
        self, resolution: tuple[int, int, int]
    ) -> None:
        matrix = _matrix(make_grid(resolution))
        system = LduSystem.from_matrix(matrix)
        psi, performance = PyamgSolver(_config()).solve_system(
            system, torch.zeros_like(matrix.source), matrix.source, matrix
        )
        expected = torch.linalg.solve(_dense(system), matrix.source)
        torch.testing.assert_close(psi, expected, rtol=1e-8, atol=1e-8)
        assert psi.dtype == matrix.source.dtype
        assert performance.solver == SolverType.PYAMG.value
        assert performance.n_iterations > 0
        assert performance.converged

    @pytest.mark.parametrize("norm", list(NormType))
    def test_every_norm_type_reduces_residual(self, norm: NormType) -> None:
        matrix = _matrix(make_grid())
        system = LduSystem.from_matrix(matrix)
        _, performance = PyamgSolver(_config(normType=norm)).solve_system(
            system, torch.zeros_like(matrix.source), matrix.source, matrix
        )
        assert performance.final_residual < performance.initial_residual

    def test_exact_guess_returns_without_iterating(self) -> None:
        matrix = _matrix(make_grid())
        system = LduSystem.from_matrix(matrix)
        exact = torch.linalg.solve(_dense(system), matrix.source)
        psi, performance = PyamgSolver(_config(tolerance=1e-8)).solve_system(
            system, exact, matrix.source, matrix
        )
        assert performance.n_iterations == 0
        torch.testing.assert_close(psi, exact)


class TestErrorHandling:
    def test_rejects_unrolled_gradient(self) -> None:
        matrix = _matrix(make_grid())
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
    psi, _ = PyamgSolver(_config()).solve(_matrix(grid))
    return psi


@pytest.mark.gpu
def test_pyamg_matches_cuda() -> None:
    """PyAMG runs on the host for both devices; only the copy differs."""
    assert_matches_cuda(_pyamg, make_grid())
