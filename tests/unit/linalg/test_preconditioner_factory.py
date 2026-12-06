"""Krylov preconditioner selection by ``PreconditionerFactory``."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.grids import make_grid

from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.gamg import GamgPreconditioner
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.preconditioner import (
    DiagonalPreconditioner,
    DicPreconditioner,
    DiluPreconditioner,
    FdicPreconditioner,
    NoPreconditioner,
)
from gridfoam.linalg.preconditioner_factory import PreconditionerFactory
from gridfoam.meta.config.fvsolution import (
    KrylovGamgConfig,
    KrylovSolverConfig,
)
from gridfoam.meta.enums import PreconditionerType, SolverType


def _matrix() -> FvMatrix:
    """Diagonal-only operator: selection does not depend on the values."""
    grid = make_grid()
    ones = torch.ones(grid.num_cells, dtype=grid.dtype)
    zeros = torch.zeros(grid.num_internal_faces, dtype=grid.dtype)
    return FvMatrix(grid, 2.0 * ones, zeros, zeros.clone(), ones)


class TestNumerics:
    @pytest.mark.parametrize(
        ("preconditioner", "expected"),
        [
            (PreconditionerType.NONE, NoPreconditioner),
            (PreconditionerType.DIAGONAL, DiagonalPreconditioner),
            (PreconditionerType.DIC, DicPreconditioner),
            (PreconditionerType.DILU, DiluPreconditioner),
            (PreconditionerType.FDIC, FdicPreconditioner),
        ],
    )
    def test_krylov_entry_selects_preconditioner(
        self, preconditioner: PreconditionerType, expected: type
    ) -> None:
        matrix = _matrix()
        config = KrylovSolverConfig(
            solver=SolverType.PCG,
            preconditioner=preconditioner,  # type: ignore[arg-type]
        )
        made = PreconditionerFactory().make(
            LduSystem.from_matrix(matrix), matrix, config
        )
        assert type(made) is expected

    def test_gamg_entry_selects_gamg_preconditioner(self) -> None:
        matrix = _matrix()
        config = KrylovGamgConfig(solver=SolverType.PCG)
        made = PreconditionerFactory().make(
            LduSystem.from_matrix(matrix), matrix, config
        )
        assert isinstance(made, GamgPreconditioner)
