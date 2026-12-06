"""Weighted Jacobi sweeps and ``smoothSolver``."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.smooth import SmoothSolver, smooth
from gridfoam.meta.config.fvsolution import SmoothSolverConfig
from gridfoam.meta.enums import SmootherType, SolverGradMode, SolverType

_JACOBI = SmootherType.WEIGHTED_JACOBI


def _matrix(grid: AxisProjectedGrid, *, skew: float = 0.0) -> FvMatrix:
    """Diagonally dominant five-point operator on ``grid``."""
    internal = grid.internal
    opts = {"dtype": grid.dtype, "device": grid.device}
    ones = torch.ones(internal.num_single_faces, **opts)
    degree = (
        torch.zeros(grid.num_cells, **opts)
        .index_add(0, internal.owner_s, ones)
        .index_add(0, internal.neighbour_s, ones)
    )
    upper = torch.zeros(grid.num_internal_faces, **opts)
    lower = torch.zeros(grid.num_internal_faces, **opts)
    upper[internal.single_idx] = -1.0 - skew
    lower[internal.single_idx] = -1.0 + skew
    source = torch.sin(3.0 * grid.cell_centers[:, 0]) + 0.5
    return FvMatrix(grid, degree + 2.0, upper, lower, source)


def _dense(system: LduSystem) -> Tensor:
    dense = torch.diag(system.diag)
    dense[system.upper_addr, system.lower_addr] += system.lower
    dense[system.lower_addr, system.upper_addr] += system.upper
    return dense


def _config(**entry: object) -> SmoothSolverConfig:
    base: dict[str, object] = {
        "tolerance": 1e-10,
        "relTol": 0.0,
        "maxIter": 2000,
    }
    base.update(entry)
    return SmoothSolverConfig.model_validate(base)


class TestErrorHandling:
    def test_negative_sweeps_raise(self) -> None:
        system = LduSystem.from_matrix(_matrix(make_grid()))
        psi = torch.zeros(system.n_cells, dtype=torch.float64)
        with pytest.raises(ValueError, match="nSweeps"):
            smooth(system, psi, psi, -1, _JACOBI)

    @pytest.mark.parametrize("omega", [0.0, -0.5, 1.5])
    def test_weight_outside_unit_interval_raises(self, omega: float) -> None:
        system = LduSystem.from_matrix(_matrix(make_grid()))
        psi = torch.zeros(system.n_cells, dtype=torch.float64)
        with pytest.raises(ValueError, match="omega"):
            smooth(system, psi, psi, 1, _JACOBI, omega=omega)

    @pytest.mark.untyped_input
    def test_unsupported_smoother_raises(self) -> None:
        system = LduSystem.from_matrix(_matrix(make_grid()))
        psi = torch.zeros(system.n_cells, dtype=torch.float64)
        with pytest.raises(ValueError, match="unsupported smoother"):
            smooth(system, psi, psi, 1, "GaussSeidel")  # type: ignore[arg-type]

    def test_solver_rejects_unrolled_gradient(self) -> None:
        matrix = _matrix(make_grid())
        system = LduSystem.from_matrix(matrix)
        with pytest.raises(RuntimeError, match="unrolling"):
            SmoothSolver(_config()).solve_system(
                system,
                torch.zeros_like(matrix.source),
                matrix.source,
                matrix,
                SolverGradMode.UNROLLED,
            )


class TestNumerics:
    def test_smooth_with_zero_sweeps_returns_input(self) -> None:
        system = LduSystem.from_matrix(_matrix(make_grid()))
        psi = torch.ones(system.n_cells, dtype=torch.float64)
        assert smooth(system, psi, psi, 0, _JACOBI) is psi

    def test_smooth_unit_weight_is_one_jacobi_step(self) -> None:
        matrix = _matrix(make_grid(), skew=0.2)
        system = LduSystem.from_matrix(matrix)
        dense = _dense(system)
        psi = torch.linspace(0.0, 1.0, system.n_cells, dtype=torch.float64)
        off_diagonal = dense - torch.diag(torch.diagonal(dense))
        expected = (matrix.source - off_diagonal @ psi) / system.diag
        result = smooth(system, psi, matrix.source, 1, _JACOBI, omega=1.0)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize("omega", [0.5, 2.0 / 3.0, 1.0])
    def test_smooth_sweeps_reduce_residual(self, omega: float) -> None:
        matrix = _matrix(make_grid())
        system = LduSystem.from_matrix(matrix)
        psi = torch.zeros_like(matrix.source)
        before = (matrix.source - system.amul(psi)).norm()
        result = smooth(system, psi, matrix.source, 10, _JACOBI, omega=omega)
        after = (matrix.source - system.amul(result)).norm()
        assert after < 0.5 * before

    def test_smooth_zero_diagonal_cell_is_unchanged(self) -> None:
        empty = torch.empty(0, dtype=torch.int64)
        values = torch.empty(0, dtype=torch.float64)
        diag = torch.tensor([2.0, 0.0], dtype=torch.float64)
        system = LduSystem.from_couplings(diag, empty, empty, values, values)
        psi = torch.tensor([0.0, 7.0], dtype=torch.float64)
        source = torch.tensor([4.0, 1.0], dtype=torch.float64)
        result = smooth(system, psi, source, 3, _JACOBI, omega=1.0)
        torch.testing.assert_close(
            result, torch.tensor([2.0, 7.0], dtype=torch.float64)
        )

    @pytest.mark.parametrize("n_sweeps", [1, 3])
    @pytest.mark.parametrize("skew", [0.0, 0.3])
    def test_smooth_solver_matches_dense_solve(
        self, n_sweeps: int, skew: float
    ) -> None:
        matrix = _matrix(make_grid(), skew=skew)
        system = LduSystem.from_matrix(matrix)
        psi, performance = SmoothSolver(_config(nSweeps=n_sweeps)).solve_system(
            system, torch.zeros_like(matrix.source), matrix.source, matrix
        )
        expected = torch.linalg.solve(_dense(system), matrix.source)
        torch.testing.assert_close(psi, expected, rtol=1e-8, atol=1e-8)
        assert performance.converged
        assert performance.solver == SolverType.SMOOTH_SOLVER.value
        assert performance.n_iterations % n_sweeps == 0

    def test_smooth_solver_max_iter_rounds_up_to_whole_sweeps(self) -> None:
        matrix = _matrix(make_grid())
        system = LduSystem.from_matrix(matrix)
        _, performance = SmoothSolver(
            _config(maxIter=5, nSweeps=4, tolerance=1e-30)
        ).solve_system(
            system, torch.zeros_like(matrix.source), matrix.source, matrix
        )
        assert performance.n_iterations == 8
        assert not performance.converged


def _sweeps(grid: AxisProjectedGrid) -> Tensor:
    matrix = _matrix(grid, skew=0.3)
    system = LduSystem.from_matrix(matrix)
    return smooth(
        system, torch.zeros_like(matrix.source), matrix.source, 5, _JACOBI
    )


@pytest.mark.gpu
def test_smooth_matches_cuda() -> None:
    assert_matches_cuda(_sweeps, make_grid())
