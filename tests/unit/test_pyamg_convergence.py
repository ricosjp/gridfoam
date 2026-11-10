"""PyAMG solves an ``FvMatrix`` and reports ``SolverPerformance``.

The residual on the record is the normalised residual from
``SolverConfig.normType``. A guess that is already accurate does not
iterate. An exhausted ``maxIter`` is not reported as converged.
"""

from __future__ import annotations

from dataclasses import replace

import torch
from tests.helpers import make_grid

from gridfoam.core.grid.interface import IGrid
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import PyamgSolverConfig
from gridfoam.meta.enums import NormType, SolverType


def _system(grid: IGrid, source: torch.Tensor) -> FvMatrix:
    """Diagonally dominant scalar or vector system on ``grid``.

    Parameters
    ----------
    grid : IGrid
        Grid whose internal faces supply the off-diagonal graph.
    source : torch.Tensor
        Right-hand side, shape ``[C]`` or ``[C, *s]``.

    Returns
    -------
    FvMatrix
        System with a constant diagonal and small symmetric couplings.
    """
    zeros = FvMatrix.zeros(grid, tuple(source.shape[1:]))
    diag = torch.full(
        (grid.num_cells,), 8.0, dtype=grid.dtype, device=grid.device
    )
    off = torch.full(
        (grid.num_internal_faces,),
        -0.2,
        dtype=grid.dtype,
        device=grid.device,
    )
    return replace(
        zeros, diag=diag, upper=off, lower=off.clone(), source=source
    )


def _config(**overrides: float | int | NormType) -> PyamgSolverConfig:
    """PyAMG entry with a finite iteration budget.

    Parameters
    ----------
    **overrides
        ``tolerance``, ``relTol``, ``maxIter`` or ``normType`` replacements.

    Returns
    -------
    PyamgSolverConfig
        Parsed PyAMG entry.
    """
    payload: dict[str, object] = {
        "solver": SolverType.PYAMG,
        "tolerance": 1e-8,
        "relTol": 0.0,
        "maxIter": 40,
        "normType": NormType.L_2,
    }
    payload.update(overrides)
    return PyamgSolverConfig.model_validate(payload)


def test_pyamg_reduces_the_true_residual() -> None:
    """A diagonally dominant system converges and satisfies ``A x = b``."""
    grid = make_grid((4, 4, 1))
    source = torch.linspace(
        1, 2, grid.num_cells, dtype=grid.dtype, device=grid.device
    )
    matrix = _system(grid, source)
    values, performance = solve(matrix, _config())
    residual = source - LduSystem.from_matrix(matrix).amul(values)

    assert performance.solver == SolverType.PYAMG.value
    assert performance.converged is True
    assert performance.n_iterations > 0
    assert performance.final_residual < performance.initial_residual
    assert residual.abs().max().item() < 1e-6


def test_pyamg_keeps_a_guess_that_already_meets_the_tolerance() -> None:
    """An accurate warm start is returned without another iteration."""
    grid = make_grid((4, 4, 1))
    source = torch.linspace(
        1, 2, grid.num_cells, dtype=grid.dtype, device=grid.device
    )
    matrix = _system(grid, source)
    solved, _first = solve(matrix, _config())
    warm = solved.detach().clone()
    values, performance = solve(matrix, _config(), warm)

    assert performance.n_iterations == 0
    assert performance.converged is True
    torch.testing.assert_close(values, warm)
    torch.testing.assert_close(warm, solved)


def test_pyamg_reports_an_exhausted_iteration_budget() -> None:
    """One iteration at a tiny tolerance does not count as converged."""
    grid = make_grid((6, 6, 1))
    source = torch.linspace(
        1, 2, grid.num_cells, dtype=grid.dtype, device=grid.device
    )
    _values, performance = solve(
        _system(grid, source),
        _config(tolerance=1e-30, maxIter=1),
    )
    assert performance.n_iterations >= 1
    assert performance.converged is False
    assert performance.final_residual > 1e-30


def test_pyamg_converges_each_vector_component() -> None:
    """A vector unknown stores one converged component record."""
    grid = make_grid((4, 4, 1))
    source = torch.zeros(
        grid.num_cells, 3, dtype=grid.dtype, device=grid.device
    )
    source[:, 1] = 0.5
    _values, performance = solve(_system(grid, source), _config())
    assert performance.n_components == 3
    assert all(component.converged for component in performance.components)


def test_pyamg_drives_a_zero_source_from_a_nonzero_guess() -> None:
    """A zero right-hand side still iterates when the guess is nonzero."""
    grid = make_grid((4, 4, 1))
    source = torch.zeros(grid.num_cells, dtype=grid.dtype, device=grid.device)
    guess = torch.ones_like(source)
    values, performance = solve(
        _system(grid, source),
        _config(tolerance=1e-8, relTol=1e-5, maxIter=40),
        guess,
    )
    assert performance.converged is True
    assert performance.n_iterations > 0
    assert values.abs().max().item() < 1e-4
    assert performance.final_residual < performance.initial_residual
