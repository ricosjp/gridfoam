"""Vector-Jacobian product of a scalar solve through one transposed solve."""

from __future__ import annotations

from typing import final, override

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from tests.helpers.matrices import five_point_matrix
from torch import Tensor

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.adjoint import attach_adjoint
from gridfoam.linalg.interfaces import ILinearSolver
from gridfoam.linalg.krylov import PBiCgStabSolver
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.performance import ScalarPerformance, SolverPerformance
from gridfoam.linalg.preconditioner_factory import PreconditionerFactory
from gridfoam.meta.config.fvsolution import KrylovSolverConfig
from gridfoam.meta.enums import PreconditionerType, SolverGradMode, SolverType


def _dense(
    diag: Tensor, upper: Tensor, lower: Tensor, system: LduSystem
) -> Tensor:
    """Differentiable dense copy of ``system`` with the given coefficients."""
    dense = torch.diag(diag).index_put(
        (system.upper_addr, system.lower_addr), lower, accumulate=True
    )
    return dense.index_put(
        (system.lower_addr, system.upper_addr), upper, accumulate=True
    )


def _solver(max_iter: int = 200) -> PBiCgStabSolver:
    config = KrylovSolverConfig.model_validate(
        {
            "solver": SolverType.PBICG_STAB,
            "preconditioner": PreconditionerType.DILU,
            "tolerance": 1e-30 if max_iter == 1 else 1e-13,
            "relTol": 0.0,
            "maxIter": max_iter,
        }
    )
    return PBiCgStabSolver(
        config, preconditioner_factory=PreconditionerFactory()
    )


def _leaves(
    matrix: FvMatrix,
) -> tuple[LduSystem, Tensor, Tensor, Tensor, Tensor]:
    base = LduSystem.from_matrix(matrix)
    diag = base.diag.clone().requires_grad_(True)
    upper = base.upper.clone().requires_grad_(True)
    lower = base.lower.clone().requires_grad_(True)
    source = matrix.source.clone().requires_grad_(True)
    return LduSystem(diag, upper, lower, base.graph), diag, upper, lower, source


def _forward(
    matrix: FvMatrix, system: LduSystem, source: Tensor, max_iter: int = 200
) -> Tensor:
    solver = _solver(max_iter)
    with torch.no_grad():
        solution, _ = solver.solve_system(
            system.without_grad(),
            torch.zeros_like(source),
            source.detach(),
            matrix,
        )
    return attach_adjoint(system, source, solution, matrix, solver)


class TestNumerics:
    @pytest.mark.parametrize("skew", [0.0, 0.3])
    def test_gradients_match_dense_autograd(self, skew: float) -> None:
        matrix = five_point_matrix(make_grid(), skew=skew)
        system, diag, upper, lower, source = _leaves(matrix)
        weights = torch.cos(torch.arange(system.n_cells, dtype=torch.float64))
        (weights * _forward(matrix, system, source)).sum().backward()

        leaves = (diag, upper, lower, source)
        ref = [t.detach().clone().requires_grad_(True) for t in leaves]
        dense = _dense(ref[0], ref[1], ref[2], system)
        reference = torch.linalg.solve(dense, ref[3])
        (weights * reference).sum().backward()
        for leaf, expected in zip(leaves, ref, strict=True):
            assert leaf.grad is not None and expected.grad is not None
            torch.testing.assert_close(
                leaf.grad, expected.grad, rtol=1e-8, atol=1e-10
            )

    def test_forward_value_is_the_solution(self) -> None:
        matrix = five_point_matrix(make_grid(), skew=0.3)
        system, diag, upper, lower, source = _leaves(matrix)
        result = _forward(matrix, system, source)
        dense = _dense(diag, upper, lower, system).detach()
        expected = torch.linalg.solve(dense, source.detach())
        assert result.requires_grad
        torch.testing.assert_close(result.detach(), expected)

    def test_source_only_gradient_is_transposed_solve(self) -> None:
        """Only the source requires grad; coefficients are constants."""
        matrix = five_point_matrix(make_grid())
        system = LduSystem.from_matrix(matrix)
        source = matrix.source.clone().requires_grad_(True)
        weights = torch.ones(system.n_cells, dtype=torch.float64)
        (weights * _forward(matrix, system, source)).sum().backward()
        dense = _dense(system.diag, system.upper, system.lower, system)
        assert source.grad is not None
        torch.testing.assert_close(
            source.grad, torch.linalg.solve(dense.T, weights)
        )


class TestErrorHandling:
    def test_unconverged_transpose_solve_raises(self) -> None:
        matrix = five_point_matrix(make_grid(), skew=0.3)
        system, _, _, _, source = _leaves(matrix)
        result = _forward(matrix, system, source, max_iter=1)
        with pytest.raises(RuntimeError, match="did not converge"):
            result.sum().backward()

    def test_rel_tol_truncated_transpose_solve_raises(self) -> None:
        matrix = five_point_matrix(make_grid(), skew=0.3)
        system, _, _, _, source = _leaves(matrix)
        tight = _solver(200)
        with torch.no_grad():
            solution, _ = tight.solve_system(
                system.without_grad(),
                torch.zeros_like(source),
                source.detach(),
                matrix,
            )
        loose_config = KrylovSolverConfig.model_validate(
            {
                "solver": SolverType.PBICG_STAB,
                "preconditioner": PreconditionerType.NONE,
                "tolerance": 1e-13,
                "relTol": 0.5,
                "maxIter": 200,
            }
        )
        loose = PBiCgStabSolver(
            loose_config, preconditioner_factory=PreconditionerFactory()
        )
        result = attach_adjoint(system, source, solution, matrix, loose)
        with pytest.raises(RuntimeError, match="stopped early on relTol"):
            result.sum().backward()

    @pytest.mark.parametrize(
        ("record", "bad_value", "match"),
        [
            (
                ScalarPerformance(1.0, 0.5, 1, converged=False, singular=True),
                0.0,
                "singular",
            ),
            (
                ScalarPerformance(1.0, float("nan"), 1, converged=False),
                0.0,
                "non-finite",
            ),
            (
                ScalarPerformance(1.0, 0.0, 1, converged=True),
                float("inf"),
                "non-finite",
            ),
        ],
    )
    def test_invalid_transpose_solve_raises(
        self, record: ScalarPerformance, bad_value: float, match: str
    ) -> None:
        @final
        class _StubSolver(ILinearSolver):
            @override
            def solve(
                self,
                matrix: FvMatrix,
                psi: Tensor | None = None,
                *,
                grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
            ) -> tuple[Tensor, SolverPerformance]:
                raise AssertionError("not called")

            @override
            def solve_system(
                self,
                system: LduSystem,
                psi: Tensor,
                source: Tensor,
                matrix: FvMatrix,
                grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
            ) -> tuple[Tensor, SolverPerformance]:
                solution = torch.full_like(source, bad_value)
                return solution, SolverPerformance.from_scalar("Stub", record)

        matrix = five_point_matrix(make_grid())
        system, _, _, _, source = _leaves(matrix)
        solution = torch.zeros_like(source)
        result = attach_adjoint(system, source, solution, matrix, _StubSolver())
        with pytest.raises(RuntimeError, match=match):
            result.sum().backward()

    def test_second_derivatives_raise(self) -> None:
        """``create_graph`` would otherwise yield silent zero curvature."""
        matrix = five_point_matrix(make_grid())
        system, _, _, _, source = _leaves(matrix)
        result = _forward(matrix, system, source)
        with pytest.raises(NotImplementedError, match="first derivatives"):
            torch.autograd.grad(result.sum(), source, create_graph=True)


def _source_gradient(grid: AxisProjectedGrid) -> Tensor:
    matrix = five_point_matrix(grid, skew=0.3)
    system, _, _, _, source = _leaves(matrix)
    _forward(matrix, system, source).square().sum().backward()
    assert source.grad is not None
    return source.grad


@pytest.mark.gpu
def test_adjoint_gradient_matches_cuda() -> None:
    """Both sides run converged Krylov solves, so compare at 1e-8."""
    assert_matches_cuda(_source_gradient, make_grid(), rtol=1e-8, atol=1e-8)
