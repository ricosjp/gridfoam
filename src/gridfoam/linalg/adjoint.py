"""Vector-Jacobian product of one scalar linear solve.

Backward solves ``A^T lambda = dL/dpsi`` with the same solver that
produced the forward solution, then returns the gradients of the
coefficients and the source.
"""

from __future__ import annotations

from typing import Any, cast, override

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.interfaces import ILinearSolver
from gridfoam.linalg.ldu import LduGraph, LduSystem
from gridfoam.meta.enums import SolverGradMode


def attach_adjoint(
    system: LduSystem,
    source: Float[Tensor, " C"],
    solution: Float[Tensor, " C"],
    matrix: FvMatrix,
    solver: ILinearSolver,
) -> Float[Tensor, " C"]:
    """Return ``solution`` with a vector-Jacobian product given by ``A^T``.

    Parameters
    ----------
    system : LduSystem
        Scalar operator whose coefficients are saved for the backward.
    source : Tensor
        Scalar right-hand side, shape ``[C]``.
    solution : Tensor
        Forward solution, shape ``[C]``, detached before it is saved.
    matrix : FvMatrix
        Field matrix passed to the transposed solve.
    solver : ILinearSolver
        Solver called on the transposed system during backward.

    Returns
    -------
    Tensor
        Carries ``solution`` with that vector-Jacobian product attached.
    """

    class _AdjointSolve(torch.autograd.Function):
        @staticmethod
        @override
        def forward(
            ctx: torch.autograd.function.FunctionCtx,
            diag: Tensor,
            upper: Tensor,
            lower: Tensor,
            _rhs: Tensor,
            lower_addr: Tensor,
            upper_addr: Tensor,
            solved: Tensor,
        ) -> Tensor:
            ctx.save_for_backward(
                diag, upper, lower, lower_addr, upper_addr, solved
            )
            return solved

        @staticmethod
        @override
        def backward(
            ctx: Any,
            *grad_outputs: Tensor,
        ) -> tuple[Tensor | None, ...]:
            return _adjoint_vjp(ctx, grad_outputs[0], matrix, solver)

    return cast(
        Tensor,
        _AdjointSolve.apply(
            system.diag,
            system.upper,
            system.lower,
            source,
            system.lower_addr,
            system.upper_addr,
            solution.detach(),
        ),
    )


def _adjoint_vjp(
    ctx: torch.autograd.function.FunctionCtx,
    grad_output: Float[Tensor, " C"],
    matrix: FvMatrix,
    solver: ILinearSolver,
) -> tuple[Tensor | None, ...]:
    """Gradients of ``A psi = source`` from one transposed solve.

    ``lambda`` solves ``A^T lambda = dL/dpsi``.  Then
    ``dL/dsource = lambda``, ``dL/ddiag_i = -lambda_i psi_i``,
    ``dL/dupper = -lambda[lower] psi[upper]`` and
    ``dL/dlower = -lambda[upper] psi[lower]``.
    """
    if torch.is_grad_enabled():
        # The transposed solve runs without a graph, so ``create_graph``
        # would return second derivatives that are silently zero.
        raise NotImplementedError(
            "linear-solve adjoints support first derivatives only"
        )
    diag, upper, lower, lower_addr, upper_addr, solved = cast(
        tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
        ctx.saved_tensors,  # pyrefly: ignore [missing-attribute]
    )
    with torch.no_grad():
        operator = LduSystem(
            diag, upper, lower, LduGraph(lower_addr, upper_addr)
        ).transposed()
        lam, performance = solver.solve_system(
            operator,
            torch.zeros_like(grad_output),
            grad_output.detach(),
            matrix,
            SolverGradMode.ADJOINT,
        )
        if not performance.converged:
            raise RuntimeError(
                f"adjoint linear solve ({performance.solver}) did not "
                f"converge after {performance.n_iterations} iterations "
                f"(residual {performance.final_residual:.6g})"
            )
        grad_diag = -lam * solved
        if upper.numel() == 0:
            grad_upper = torch.zeros_like(upper)
            grad_lower = torch.zeros_like(lower)
        else:
            grad_upper = -lam[lower_addr] * solved[upper_addr]
            grad_lower = -lam[upper_addr] * solved[lower_addr]
    return grad_diag, grad_upper, grad_lower, lam, None, None, None
