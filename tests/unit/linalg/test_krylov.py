"""PCG, PBiCG and PBiCGStab on small LDU systems."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from tests.helpers.matrices import dense_ldu, five_point_matrix
from torch import Tensor

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.linalg.gamg import GamgPreconditioner
from gridfoam.linalg.krylov import PBiCgSolver, PBiCgStabSolver, PcgSolver
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.preconditioner import NoPreconditioner
from gridfoam.linalg.preconditioner_factory import PreconditionerFactory
from gridfoam.meta.config.fvsolution import (
    KrylovGamgConfig,
    KrylovSolverConfig,
)
from gridfoam.meta.enums import PreconditionerType, SolverGradMode, SolverType

type Solver = PcgSolver | PBiCgSolver | PBiCgStabSolver

_SOLVERS: dict[SolverType, type[Solver]] = {
    SolverType.PCG: PcgSolver,
    SolverType.PBICG: PBiCgSolver,
    SolverType.PBICG_STAB: PBiCgStabSolver,
}


def _solver(
    kind: SolverType,
    preconditioner: PreconditionerType = PreconditionerType.NONE,
    **controls: float | int,
) -> Solver:
    entry: dict[str, object] = {
        "solver": kind,
        "preconditioner": preconditioner,
        "tolerance": 1e-12,
        "relTol": 0.0,
        "maxIter": 200,
    }
    entry.update(controls)
    config = KrylovSolverConfig.model_validate(entry)
    return _SOLVERS[kind](
        config, preconditioner_factory=PreconditionerFactory()
    )


_CASES = [
    (SolverType.PCG, PreconditionerType.NONE, 0.0),
    (SolverType.PCG, PreconditionerType.DIAGONAL, 0.0),
    (SolverType.PCG, PreconditionerType.DIC, 0.0),
    (SolverType.PCG, PreconditionerType.FDIC, 0.0),
    (SolverType.PBICG, PreconditionerType.NONE, 0.3),
    (SolverType.PBICG, PreconditionerType.DILU, 0.3),
    (SolverType.PBICG_STAB, PreconditionerType.DIAGONAL, 0.3),
    (SolverType.PBICG_STAB, PreconditionerType.DILU, 0.3),
]


class TestNumerics:
    @pytest.mark.parametrize(("kind", "preconditioner", "skew"), _CASES)
    def test_matches_dense_solve(
        self,
        kind: SolverType,
        preconditioner: PreconditionerType,
        skew: float,
    ) -> None:
        matrix = five_point_matrix(make_grid(), skew=skew)
        system = LduSystem.from_matrix(matrix)
        psi, performance = _solver(kind, preconditioner).solve_system(
            system, torch.zeros_like(matrix.source), matrix.source, matrix
        )
        expected = torch.linalg.solve(dense_ldu(system), matrix.source)
        torch.testing.assert_close(psi, expected, rtol=1e-9, atol=1e-9)
        assert performance.converged
        assert performance.solver == kind.value
        assert 0 < performance.n_iterations <= system.n_cells
        assert performance.final_residual < performance.initial_residual

    @pytest.mark.parametrize("kind", list(_SOLVERS))
    def test_exact_guess_returns_without_iterating(
        self, kind: SolverType
    ) -> None:
        matrix = five_point_matrix(make_grid(), skew=0.2)
        system = LduSystem.from_matrix(matrix)
        exact = torch.linalg.solve(dense_ldu(system), matrix.source)
        psi, performance = _solver(kind, tolerance=1e-8).solve_system(
            system, exact, matrix.source, matrix
        )
        assert performance.n_iterations == 0
        assert performance.converged
        torch.testing.assert_close(psi, exact)

    @pytest.mark.parametrize("kind", list(_SOLVERS))
    def test_min_iter_forces_iterations_past_tolerance(
        self, kind: SolverType
    ) -> None:
        matrix = five_point_matrix(make_grid(), skew=0.2)
        system = LduSystem.from_matrix(matrix)
        _, performance = _solver(kind, tolerance=10.0, minIter=3).solve_system(
            system, torch.zeros_like(matrix.source), matrix.source, matrix
        )
        assert performance.n_iterations == 3

    @pytest.mark.parametrize("kind", list(_SOLVERS))
    def test_zero_max_iter_runs_one_iteration(self, kind: SolverType) -> None:
        matrix = five_point_matrix(make_grid(), skew=0.2)
        system = LduSystem.from_matrix(matrix)
        _, performance = _solver(kind, maxIter=0).solve_system(
            system, torch.zeros_like(matrix.source), matrix.source, matrix
        )
        assert performance.n_iterations == 1
        assert not performance.converged

    @pytest.mark.parametrize("kind", list(_SOLVERS))
    def test_zero_operator_reports_singular_with_finite_result(
        self, kind: SolverType
    ) -> None:
        matrix = five_point_matrix(make_grid())
        system = LduSystem.from_matrix(matrix * 0.0)
        psi, performance = _solver(kind).solve_system(
            system, torch.zeros_like(matrix.source), matrix.source, matrix
        )
        assert performance.singular
        assert not performance.converged
        assert bool(torch.isfinite(psi).all())

    @pytest.mark.parametrize(
        ("kind", "skew"),
        [
            (SolverType.PCG, 0.0),
            (SolverType.PBICG, 0.3),
            (SolverType.PBICG_STAB, 0.3),
        ],
    )
    def test_unrolled_gradient_matches_dense(
        self, kind: SolverType, skew: float
    ) -> None:
        matrix = five_point_matrix(make_grid(), skew=skew)
        system = LduSystem.from_matrix(matrix)
        source = matrix.source.clone().requires_grad_(True)
        weights = torch.linspace(1.0, 2.0, system.n_cells, dtype=torch.float64)
        psi, _ = _solver(kind).solve_preconditioned(
            system,
            torch.zeros_like(source),
            source,
            NoPreconditioner(),
            grad_mode=SolverGradMode.UNROLLED,
        )
        (weights * psi).sum().backward()
        expected = torch.linalg.solve(dense_ldu(system).T, weights)
        assert source.grad is not None
        torch.testing.assert_close(source.grad, expected, rtol=1e-8, atol=1e-8)

    def test_pcg_normalizes_the_pivot_before_testing_singularity(self) -> None:
        # For A = 1e-25 and b = 1e-5 the first pivot is 1e-35.
        # Dividing by the residual scale gives 1e-30, above float32 tiny.
        diag = torch.tensor([1e-25], dtype=torch.float32)
        source = torch.tensor([1e-5], dtype=diag.dtype)
        empty = torch.empty(0, dtype=torch.long)
        system = LduSystem.from_couplings(
            diag, empty, empty, diag[:0], diag[:0]
        )
        psi, record = _solver(
            SolverType.PCG, tolerance=1e-6
        ).solve_preconditioned(
            system, torch.zeros_like(source), source, NoPreconditioner()
        )
        assert record.converged
        assert not record.singular
        torch.testing.assert_close(psi, source / diag)

    def test_pbicgstab_keeps_partial_update_on_singular_correction(
        self,
    ) -> None:
        # A maps [1, 0] to [1, 1]. The remaining [0, -1] is in ker(A).
        diag = torch.tensor([1.0, 0.0], dtype=torch.float64)
        system = LduSystem.from_couplings(
            diag, torch.tensor([0]), torch.tensor([1]), diag[1:], diag[:1]
        )
        source = diag.clone()
        psi, record = _solver(SolverType.PBICG_STAB).solve_preconditioned(
            system, torch.zeros_like(diag), source, NoPreconditioner()
        )
        assert record.singular
        torch.testing.assert_close(psi, source)

    def test_adjoint_mode_does_not_track_guess_gradient(self) -> None:
        matrix = five_point_matrix(make_grid())
        system = LduSystem.from_matrix(matrix)
        guess = torch.zeros_like(matrix.source).requires_grad_(True)
        psi, _ = _solver(SolverType.PCG).solve_preconditioned(
            system, guess, matrix.source, NoPreconditioner()
        )
        assert not psi.requires_grad

    def test_gamg_preconditioned_pcg_matches_dense(self) -> None:
        matrix = five_point_matrix(make_grid())
        system = LduSystem.from_matrix(matrix)
        config = KrylovGamgConfig.model_validate(
            {"solver": SolverType.PCG, "tolerance": 1e-12, "maxIter": 100}
        )
        solver = PcgSolver(
            config, preconditioner_factory=PreconditionerFactory()
        )
        psi, performance = solver.solve_system(
            system, torch.zeros_like(matrix.source), matrix.source, matrix
        )
        expected = torch.linalg.solve(dense_ldu(system), matrix.source)
        torch.testing.assert_close(psi, expected, rtol=1e-9, atol=1e-9)
        assert performance.converged


class TestErrorHandling:
    def test_pbicg_with_gamg_preconditioner_raises(self) -> None:
        matrix = five_point_matrix(make_grid())
        system = LduSystem.from_matrix(matrix)
        gamg = GamgPreconditioner(
            system, matrix, KrylovGamgConfig(solver=SolverType.PCG)
        )
        with pytest.raises(NotImplementedError, match="transpose"):
            _solver(SolverType.PBICG).solve_preconditioned(
                system, torch.zeros_like(matrix.source), matrix.source, gamg
            )


def _pbicgstab(grid: AxisProjectedGrid) -> Tensor:
    matrix = five_point_matrix(grid, skew=0.3)
    system = LduSystem.from_matrix(matrix)
    psi, _ = _solver(
        SolverType.PBICG_STAB, PreconditionerType.DILU
    ).solve_system(
        system, torch.zeros_like(matrix.source), matrix.source, matrix
    )
    return psi


@pytest.mark.gpu
def test_pbicgstab_matches_cuda() -> None:
    """Iteration counts may differ by rounding, so compare at 1e-8."""
    assert_matches_cuda(_pbicgstab, make_grid(), rtol=1e-8, atol=1e-8)
