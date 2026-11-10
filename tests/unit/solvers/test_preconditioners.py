"""Preconditioners act on an LDU system built from an ``FvMatrix``.

``none`` copies the residual. ``diagonal`` scales by the reciprocal of
that system's diagonal. An unknown preconditioner name is rejected when
the Krylov entry is parsed.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from pydantic import ValidationError
from tests.helpers import make_grid

from gridfoam.core.grid.interface import IGrid
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.preconditioner import (
    DiagonalPreconditioner,
    DicPreconditioner,
    DiluPreconditioner,
    FdicPreconditioner,
    NoPreconditioner,
)
from gridfoam.linalg.preconditioner_factory import PreconditionerFactory
from gridfoam.meta.config.fvsolution import parse_solver_config
from gridfoam.meta.enums import PreconditionerType, SolverType


def _diagonal_matrix(grid: IGrid, diag_value: float) -> FvMatrix:
    """Scalar matrix whose diagonal is constant and whose couplings are zero.

    Parameters
    ----------
    grid : IGrid
        Grid that sizes the matrix.
    diag_value : float
        Value written on every diagonal entry.

    Returns
    -------
    FvMatrix
        Diagonal operator on ``grid``.
    """
    zeros = FvMatrix.zeros(grid, ())
    diag = torch.full(
        (grid.num_cells,), diag_value, dtype=grid.dtype, device=grid.device
    )
    return replace(zeros, diag=diag)


def test_diagonal_preconditioner_scales_by_reciprocal_diagonal() -> None:
    """A diagonal LDU system scales the residual by ``1 / diag``."""
    grid = make_grid((4, 4, 1))
    matrix = _diagonal_matrix(grid, 4.0)
    system = LduSystem.from_matrix(matrix)
    residual = torch.ones(grid.num_cells, dtype=grid.dtype, device=grid.device)
    scaled = DiagonalPreconditioner(system).apply(residual)
    assert torch.allclose(scaled, residual * 0.25)


def test_no_preconditioner_leaves_the_residual_unchanged() -> None:
    """``none`` returns a copy of the residual."""
    grid = make_grid((4, 4, 1))
    matrix = _diagonal_matrix(grid, 4.0)
    system = LduSystem.from_matrix(matrix)
    residual = torch.randn(grid.num_cells, dtype=grid.dtype, device=grid.device)
    applied = NoPreconditioner().apply(residual)
    assert torch.allclose(applied, residual)
    assert applied is not residual

    factory = PreconditionerFactory()
    config = parse_solver_config(
        {"solver": SolverType.PCG, "preconditioner": PreconditionerType.NONE}
    )
    assert isinstance(factory.make(system, matrix, config), NoPreconditioner)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (PreconditionerType.DIAGONAL, DiagonalPreconditioner),
        (PreconditionerType.DIC, DicPreconditioner),
        (PreconditionerType.DILU, DiluPreconditioner),
        (PreconditionerType.FDIC, FdicPreconditioner),
    ],
)
def test_factory_selects_the_named_preconditioner(
    name: PreconditionerType,
    expected: type,
) -> None:
    """The factory builds the preconditioner named on the Krylov entry."""
    grid = make_grid((4, 4, 1))
    matrix = _diagonal_matrix(grid, 4.0)
    system = LduSystem.from_matrix(matrix)
    config = parse_solver_config(
        {"solver": SolverType.PCG, "preconditioner": name}
    )
    built = PreconditionerFactory().make(system, matrix, config)
    assert isinstance(built, expected)


def test_unknown_preconditioner_is_rejected_at_parse() -> None:
    """A preconditioner outside the Krylov set fails validation."""
    with pytest.raises(ValidationError):
        parse_solver_config(
            {"solver": SolverType.PCG, "preconditioner": "jacobi"}
        )
