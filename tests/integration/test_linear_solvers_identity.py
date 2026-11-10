"""PCG, PBiCGStab and PyAMG recover a diagonal identity system."""

from __future__ import annotations

import pytest
import torch
from tests.helpers import make_grid

from gridfoam.core.grid.interface import IGrid
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import (
    KrylovSolverConfig,
    PyamgSolverConfig,
    SolverConfig,
)
from gridfoam.meta.enums import PreconditionerType, SolverType


def _identity(grid: IGrid) -> tuple[FvMatrix, torch.Tensor]:
    """Return ``I x = b`` on ``grid`` and the known source ``b``.

    Parameters
    ----------
    grid : IGrid
        Mesh that sizes the matrix.

    Returns
    -------
    matrix : FvMatrix
        Diagonal of ones and zero off-diagonal couplings.
    source : torch.Tensor
        Right-hand side, shape ``[C]``.
    """
    source = torch.linspace(
        0.2,
        1.7,
        grid.num_cells,
        dtype=grid.dtype,
        device=grid.device,
    )
    zeros = torch.zeros(
        grid.num_internal_faces, dtype=source.dtype, device=source.device
    )
    matrix = FvMatrix(
        grid,
        torch.ones(grid.num_cells, dtype=source.dtype, device=source.device),
        zeros,
        zeros.clone(),
        source,
    )
    return matrix, source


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
def test_diagonal_identity_is_recovered(config: SolverConfig) -> None:
    """The solution of ``I x = b`` matches ``b`` within ``1e-8``."""
    grid = make_grid((4, 4, 1))
    matrix, source = _identity(grid)
    solution, _performance = solve(matrix, config)
    torch.testing.assert_close(solution, source, atol=1.0e-8, rtol=1.0e-8)
