"""PCG and PBiCGStab report one residual record per component.

Both solve a diagonal identity system through ``solve``. A loose absolute
tolerance returns the initial guess without iterating. Residuals are the
normalised values stored on ``SolverPerformance``.
"""

from __future__ import annotations

from dataclasses import replace

import torch
from tests.helpers import make_grid

from gridfoam.core.grid.interface import IGrid
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import KrylovSolverConfig
from gridfoam.meta.enums import NormType, PreconditionerType, SolverType


def _identity(grid: IGrid, source: torch.Tensor) -> FvMatrix:
    """Diagonal identity matrix with ``source`` as the right-hand side.

    Parameters
    ----------
    grid : IGrid
        Grid that sizes the couplings.
    source : torch.Tensor
        Right-hand side, shape ``[C]`` or ``[C, *s]``.

    Returns
    -------
    FvMatrix
        Operator whose diagonal is one and whose face couplings are zero.
    """
    zeros = FvMatrix.zeros(grid, tuple(source.shape[1:]))
    diag = torch.ones(grid.num_cells, dtype=grid.dtype, device=grid.device)
    return replace(zeros, diag=diag, source=source)


def _krylov(
    solver: SolverType, *, tolerance: float, max_iter: int
) -> KrylovSolverConfig:
    """Krylov entry with no preconditioner and an L2 residual.

    Parameters
    ----------
    solver : SolverType
        PCG or PBiCGStab.
    tolerance : float
        Absolute residual tolerance.
    max_iter : int
        Iteration budget.

    Returns
    -------
    KrylovSolverConfig
        Parsed solver entry.
    """
    return KrylovSolverConfig.model_validate(
        {
            "solver": solver,
            "preconditioner": PreconditionerType.NONE,
            "tolerance": tolerance,
            "relTol": 0.0,
            "maxIter": max_iter,
            "normType": NormType.L_2,
        }
    )


def test_pcg_reports_one_converged_component() -> None:
    """Scalar PCG recovers the source of an identity system."""
    grid = make_grid((4, 4, 1))
    torch.manual_seed(0)
    source = torch.randn(grid.num_cells, dtype=grid.dtype, device=grid.device)
    values, performance = solve(
        _identity(grid, source),
        _krylov(SolverType.PCG, tolerance=1e-10, max_iter=50),
    )

    torch.testing.assert_close(values, source)
    assert performance.solver == SolverType.PCG.value
    assert performance.n_components == 1
    assert performance.n_iterations >= 1
    assert performance.initial_residual >= 0.0
    assert performance.final_residual >= 0.0
    assert performance.converged is True


def test_pcg_reports_one_record_per_vector_component() -> None:
    """Vector PCG keeps the source shape and converges every component."""
    grid = make_grid((4, 4, 1))
    torch.manual_seed(0)
    source = torch.randn(
        grid.num_cells, 3, dtype=grid.dtype, device=grid.device
    )
    values, performance = solve(
        _identity(grid, source),
        _krylov(SolverType.PCG, tolerance=1e-10, max_iter=50),
    )

    torch.testing.assert_close(values, source)
    assert performance.n_components == 3
    assert performance.solver == SolverType.PCG.value
    assert performance.converged is True
    assert all(component.converged for component in performance.components)


def test_pbicgstab_returns_the_guess_when_already_within_tolerance() -> None:
    """A tolerance above the initial residual returns the zero guess."""
    grid = make_grid((4, 4, 1))
    source = torch.ones(grid.num_cells, dtype=grid.dtype, device=grid.device)
    values, performance = solve(
        _identity(grid, source),
        _krylov(SolverType.PBICG_STAB, tolerance=2.0, max_iter=1),
    )

    assert torch.allclose(values, torch.zeros_like(source))
    assert performance.solver == SolverType.PBICG_STAB.value
    assert performance.n_iterations == 0
    assert performance.converged is True
    assert performance.initial_residual == performance.final_residual


def test_pbicgstab_converges_an_identity_system() -> None:
    """PBiCGStab solves the same diagonal system as PCG."""
    grid = make_grid((4, 4, 1))
    torch.manual_seed(1)
    source = torch.randn(grid.num_cells, dtype=grid.dtype, device=grid.device)
    values, performance = solve(
        _identity(grid, source),
        _krylov(SolverType.PBICG_STAB, tolerance=1e-10, max_iter=20),
    )

    torch.testing.assert_close(values, source)
    assert performance.converged is True
    assert 0 < performance.n_iterations <= 20
    assert performance.final_residual <= performance.initial_residual
