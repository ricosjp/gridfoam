"""Segregated solves of each component of a finite-volume unknown.

Vector and tensor unknowns are solved one component at a time, including
component-specific boundary diagonals. ``adjoint`` runs the numerical
kernel without gradient tracking and attaches the transposed
vector-Jacobian product from :mod:`gridfoam.linalg.adjoint`.
``unrolled`` records the kernel.
"""

from __future__ import annotations

from itertools import product
from typing import assert_never

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.adjoint import attach_adjoint, check_adjoint_solve
from gridfoam.linalg.interfaces import ILinearSolver
from gridfoam.linalg.ldu import LduSystem, scalar_source
from gridfoam.linalg.performance import ScalarPerformance, SolverPerformance
from gridfoam.meta.enums import SolverGradMode


def solve_components(
    matrix: FvMatrix,
    psi: Tensor | None,
    solver: ILinearSolver,
    *,
    grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
) -> tuple[Tensor, SolverPerformance]:
    """Solve each component and differentiate according to ``grad_mode``.

    Parameters
    ----------
    matrix : FvMatrix
        Volume-integrated system. Boundary diagonals stay in
        ``internal_coeffs``.
    psi : Tensor or None
        Initial guess, the same shape as ``matrix.source``. ``None``
        starts from zero. The guess is not differentiated.
    solver : ILinearSolver
        Solves one scalar system. An adjoint backward calls the same
        solver on the transposed system.
    grad_mode : SolverGradMode, optional
        ``adjoint`` attaches one transposed solve after verifying that
        each differentiated forward component converged to its absolute
        ``tolerance`` with finite values. ``unrolled`` records
        ``solver.solve_system`` on Krylov solvers; the initial guess and
        preconditioner factors remain detached in both modes.

    Returns
    -------
    values : Tensor
        Solution, the same shape as ``matrix.source``.
    performance : SolverPerformance
        Residuals assembled across components.

    Raises
    ------
    ValueError
        ``psi`` does not match ``matrix.source.shape``.
    RuntimeError
        ``grad_mode`` is ``adjoint``, gradients are enabled for a
        component, and its forward solve failed to converge to absolute
        ``tolerance``, hit a singular pivot, or produced non-finite
        values.
    """
    if psi is not None and psi.shape != matrix.source.shape:
        raise ValueError("psi and the matrix source must have the same shape")
    columns = []
    records: list[ScalarPerformance] = []
    solver_name = ""
    for index in _components(matrix.component_shape):
        source = scalar_source(matrix, index)
        system = LduSystem.from_matrix(matrix, index)
        guess = _guess(psi, source, index)
        match grad_mode:
            case SolverGradMode.ADJOINT:
                with torch.no_grad():
                    solution, performance = solver.solve_system(
                        system.without_grad(),
                        guess,
                        source.detach(),
                        matrix,
                        grad_mode,
                    )
                if torch.is_grad_enabled() and _needs_grad(system, source):
                    check_adjoint_solve(
                        performance,
                        solution,
                        stage="forward",
                        component=index,
                    )
                    solution = attach_adjoint(
                        system, source, solution, matrix, solver
                    )
            case SolverGradMode.UNROLLED:
                solution, performance = solver.solve_system(
                    system, guess, source, matrix, grad_mode
                )
            case _:
                assert_never(grad_mode)
        columns.append(solution)
        records.append(performance.components[0])
        solver_name = performance.solver
    return _stack(columns, matrix.source), SolverPerformance.combine(
        solver_name, records
    )


def _needs_grad(system: LduSystem, source: Float[Tensor, " C"]) -> bool:
    return (
        system.diag.requires_grad
        or system.upper.requires_grad
        or system.lower.requires_grad
        or source.requires_grad
    )


def _guess(
    psi: Float[Tensor, " C *s"] | None,
    source: Float[Tensor, " C"],
    index: tuple[int, ...],
) -> Float[Tensor, " C"]:
    if psi is None:
        return torch.zeros_like(source)
    column = psi if index == () else psi[(slice(None), *index)]
    return column.detach().contiguous()


def _components(shape: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Index every scalar unknown inside ``shape``.

    ``()`` is one pressure-like scalar and returns ``[()]``. ``(3,)``
    is a velocity and returns ``[(0,), (1,), (2,)]``. ``(3, 3)`` is a
    tensor and returns the nine pairs ``(0, 0)`` through ``(2, 2)``,
    with the last axis changing fastest.
    """
    return list(product(*(range(size) for size in shape)))


def _stack(
    columns: list[Float[Tensor, " C"]], like: Float[Tensor, " C *s"]
) -> Float[Tensor, " C *s"]:
    return torch.stack(columns, dim=-1).reshape(
        (like.shape[0],) + like.shape[1:]
    )
