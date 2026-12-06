"""GAMG solver and preconditioner."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.gamg import GamgPreconditioner, GamgSolver
from gridfoam.linalg.ldu import LduSystem
from gridfoam.meta.config.fvsolution import GamgSolverConfig, KrylovGamgConfig
from gridfoam.meta.enums import AgglomeratorType, SolverGradMode, SolverType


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


def _config(**entry: object) -> GamgSolverConfig:
    base: dict[str, object] = {
        "tolerance": 1e-11,
        "relTol": 0.0,
        "maxIter": 100,
        "nCellsInCoarsestLevel": 4,
    }
    base.update(entry)
    gamg = {
        key: base.pop(key)
        for key in list(base)
        if key not in {"tolerance", "relTol", "maxIter", "minIter"}
    }
    return GamgSolverConfig.model_validate({**base, "gamg": gamg})


class TestNumerics:
    @pytest.mark.parametrize("agglomerator", list(AgglomeratorType))
    @pytest.mark.parametrize("skew", [0.0, 0.3])
    def test_solver_matches_dense_solve(
        self, agglomerator: AgglomeratorType, skew: float
    ) -> None:
        matrix = _matrix(make_grid((8, 8, 1)), skew=skew)
        system = LduSystem.from_matrix(matrix)
        solver = GamgSolver(_config(agglomerator=agglomerator))
        psi, performance = solver.solve_system(
            system, torch.zeros_like(matrix.source), matrix.source, matrix
        )
        expected = torch.linalg.solve(_dense(system), matrix.source)
        torch.testing.assert_close(psi, expected, rtol=1e-8, atol=1e-8)
        assert performance.converged
        assert performance.solver == SolverType.GAMG.value
        assert performance.final_residual < 1e-11

    @pytest.mark.parametrize("scale_correction", [True, False])
    def test_scale_correction_on_or_off_converges(
        self, scale_correction: bool
    ) -> None:
        matrix = _matrix(make_grid((8, 8, 1)))
        system = LduSystem.from_matrix(matrix)
        solver = GamgSolver(
            _config(scaleCorrection=scale_correction, nPreSweeps=1)
        )
        _, performance = solver.solve_system(
            system, torch.zeros_like(matrix.source), matrix.source, matrix
        )
        assert performance.converged

    def test_field_solve_satisfies_matrix_equation(self) -> None:
        matrix = _matrix(make_grid())
        psi, performance = GamgSolver(_config()).solve(matrix)
        assert psi.shape == matrix.source.shape
        torch.testing.assert_close(
            matrix.multiply(psi), matrix.source, rtol=1e-8, atol=1e-8
        )
        assert performance.n_components == 1

    @pytest.mark.parametrize("n_cycles", [1, 2, 4])
    def test_preconditioner_reduces_residual(self, n_cycles: int) -> None:
        matrix = _matrix(make_grid((8, 8, 1)))
        system = LduSystem.from_matrix(matrix)
        config = KrylovGamgConfig.model_validate(
            {"solver": SolverType.PCG, "gamg": {"nVcycles": n_cycles}}
        )
        residual = matrix.source
        correction = GamgPreconditioner(system, matrix, config).apply(residual)
        remaining = residual - system.amul(correction)
        assert remaining.norm() < 0.2 * residual.norm()

    def test_zero_cycles_return_zero_correction(self) -> None:
        matrix = _matrix(make_grid())
        system = LduSystem.from_matrix(matrix)
        config = KrylovGamgConfig.model_validate(
            {"solver": SolverType.PCG, "gamg": {"nVcycles": 0}}
        )
        correction = GamgPreconditioner(system, matrix, config).apply(
            matrix.source
        )
        torch.testing.assert_close(correction, torch.zeros_like(correction))


class TestErrorHandling:
    def test_solver_rejects_unrolled_gradient(self) -> None:
        matrix = _matrix(make_grid())
        system = LduSystem.from_matrix(matrix)
        with pytest.raises(RuntimeError, match="unrolling"):
            GamgSolver(_config()).solve_system(
                system,
                torch.zeros_like(matrix.source),
                matrix.source,
                matrix,
                SolverGradMode.UNROLLED,
            )

    def test_preconditioner_transpose_raises(self) -> None:
        matrix = _matrix(make_grid())
        system = LduSystem.from_matrix(matrix)
        preconditioner = GamgPreconditioner(
            system, matrix, KrylovGamgConfig(solver=SolverType.PCG)
        )
        with pytest.raises(NotImplementedError, match="PBiCG"):
            preconditioner.apply_transpose(matrix.source)


def _gamg(grid: AxisProjectedGrid) -> Tensor:
    matrix = _matrix(grid, skew=0.3)
    system = LduSystem.from_matrix(matrix)
    psi, _ = GamgSolver(_config(cacheAgglomeration=False)).solve_system(
        system, torch.zeros_like(matrix.source), matrix.source, matrix
    )
    return psi


@pytest.mark.gpu
def test_gamg_matches_cuda() -> None:
    """Both devices converge to 1e-11, so compare at 1e-8."""
    assert_matches_cuda(_gamg, make_grid((8, 8, 1)), rtol=1e-8, atol=1e-8)
