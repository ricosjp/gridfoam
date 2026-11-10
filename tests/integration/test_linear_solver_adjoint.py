"""Adjoint of one identity solve returns the source and the diagonal."""

from __future__ import annotations

import pytest
import torch
from tests.helpers import make_grid

from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import (
    KrylovSolverConfig,
    PyamgSolverConfig,
    SolverConfig,
)
from gridfoam.meta.enums import PreconditionerType, SolverGradMode, SolverType


def _tracked_identity() -> tuple[FvMatrix, torch.Tensor, torch.Tensor]:
    """Build ``I x = b`` whose diagonal and source require gradients.

    Returns
    -------
    matrix : FvMatrix
        Identity operator on a ``4 x 4 x 1`` grid.
    diag : torch.Tensor
        Diagonal of ones, with ``requires_grad``.
    source : torch.Tensor
        Known right-hand side, with ``requires_grad``.
    """
    grid = make_grid((4, 4, 1))
    source = torch.linspace(
        0.2, 1.7, grid.num_cells, dtype=grid.dtype, device=grid.device
    ).requires_grad_(True)
    diag = torch.ones(
        grid.num_cells, dtype=grid.dtype, device=grid.device
    ).requires_grad_(True)
    zeros = torch.zeros(
        grid.num_internal_faces, dtype=grid.dtype, device=grid.device
    )
    matrix = FvMatrix(grid, diag, zeros, zeros.clone(), source)
    return matrix, diag, source


@pytest.mark.parametrize(
    "config",
    [
        KrylovSolverConfig(
            solver=SolverType.PCG,
            preconditioner=PreconditionerType.NONE,
            tolerance=1.0e-12,
            rel_tol=0.0,
            max_iter=20,
        ),
        KrylovSolverConfig(
            solver=SolverType.PBICG_STAB,
            preconditioner=PreconditionerType.NONE,
            tolerance=1.0e-12,
            rel_tol=0.0,
            max_iter=20,
        ),
        PyamgSolverConfig(tolerance=1.0e-12, rel_tol=0.0, max_iter=5),
    ],
    ids=["PCG", "PBiCGStab", "PyAMG"],
)
def test_identity_adjoint_reaches_source_and_diagonal(
    config: SolverConfig,
) -> None:
    """``sum(x)`` differentiates to the diagonal and to ``-x``.

    On ``I x = b``, ``x`` is ``b``. The implicit adjoint of ``sum(x)``
    therefore has source gradient ``1`` (the matrix diagonal) and
    diagonal gradient ``-b``.
    """
    matrix, diag, source = _tracked_identity()
    solution, _performance = solve(
        matrix, config, grad_mode=SolverGradMode.ADJOINT
    )
    grad_diag, grad_source = torch.autograd.grad(solution.sum(), (diag, source))
    torch.testing.assert_close(solution, source, atol=1.0e-8, rtol=1.0e-8)
    torch.testing.assert_close(
        grad_source, diag.detach(), atol=1.0e-6, rtol=1.0e-6
    )
    torch.testing.assert_close(
        grad_diag, -source.detach(), atol=1.0e-6, rtol=1.0e-6
    )
