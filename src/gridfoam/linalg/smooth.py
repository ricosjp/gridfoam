"""Weighted Jacobi smoother for ``smoothSolver`` and GAMG.

``smooth`` applies one sweep.  :class:`SmoothSolver` repeats it until
the residual meets the ``smoothSolver`` tolerance.  ``weightedJacobi``
adds ``omega`` times the Jacobi step on every cell at once.  The same
sweep is also called damped Jacobi, and ``omega`` defaults to ``2/3``.
"""

from __future__ import annotations

from typing import override

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg._components import solve_components
from gridfoam.linalg.interfaces import ILinearSolver
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.performance import (
    ScalarPerformance,
    SolverPerformance,
    converged,
    iteration_limit,
    norm_factor,
    normalised_residual,
)
from gridfoam.meta.config.fvsolution import SmoothSolverConfig
from gridfoam.meta.enums import SmootherType, SolverGradMode
from gridfoam.utils.safe import safe_reciprocal


def smooth(
    system: LduSystem,
    psi: Float[Tensor, " C"],
    source: Float[Tensor, " C"],
    n_sweeps: int,
    smoother: SmootherType,
    *,
    omega: float = 2.0 / 3.0,
) -> Float[Tensor, " C"]:
    """Apply ``n_sweeps`` of weighted Jacobi.

    Parameters
    ----------
    system : LduSystem
        Scalar LDU operator.
    psi : Tensor
        Initial field.
    source : Tensor
        Right-hand side.
    n_sweeps : int
        Number of sweeps.  Zero returns ``psi``.
    smoother : SmootherType
        Sweep to apply.  Only ``weightedJacobi`` is implemented.
    omega : float, optional
        Weight of the Jacobi step, in ``(0, 1]``.  The default is
        ``2/3``.

    Returns
    -------
    Tensor
        Updated field.
    """
    if n_sweeps < 0:
        raise ValueError("nSweeps must be zero or positive")
    if smoother is not SmootherType.WEIGHTED_JACOBI:
        raise ValueError(f"unsupported smoother: {smoother}")
    if n_sweeps == 0:
        return psi
    return _weighted_jacobi(system, psi, source, n_sweeps, omega)


class SmoothSolver(ILinearSolver):
    """Iterative solver driven by weighted Jacobi sweeps."""

    def __init__(self, config: SmoothSolverConfig) -> None:
        self.config = config

    @override
    def solve(
        self,
        matrix: FvMatrix,
        psi: Tensor | None = None,
        *,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    ) -> tuple[Tensor, SolverPerformance]:
        return solve_components(matrix, psi, self, grad_mode=grad_mode)

    @override
    def solve_system(
        self,
        system: LduSystem,
        psi: Tensor,
        source: Tensor,
        matrix: FvMatrix,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    ) -> tuple[Tensor, SolverPerformance]:
        """Iterate weighted Jacobi until the residual meets the tolerance.

        Matches OpenFOAM ``smoothSolver::solve``.

        Parameters
        ----------
        system : LduSystem
            Scalar matrix of this component.
        psi : Tensor
            Initial guess, shape ``[C]``, detached and cloned before
            the convergence test.
        source : Tensor
            Scalar right-hand side, shape ``[C]``.
        matrix : FvMatrix
            Field matrix that owns ``system``.
        grad_mode : SolverGradMode, optional
            Raises ``RuntimeError`` for ``unrolled``, and detaches the
            unknown in every other mode.

        Returns
        -------
        values : Tensor
            Scalar solution, shape ``[C]``.
        performance : SolverPerformance
            Residual record of the Jacobi iteration.
        """
        if grad_mode is SolverGradMode.UNROLLED:
            raise RuntimeError(
                f"{type(self).__name__} cannot differentiate by unrolling"
            )
        config = self.config
        n_sweeps = config.n_sweeps
        psi = psi.detach().clone()
        product = system.amul(psi)
        residual = source - product
        norm = config.norm_type
        factor = norm_factor(system, psi, source, product, norm)
        initial = normalised_residual(residual, factor, norm)
        done = converged(initial, initial, config.tolerance, config.rel_tol)
        record = ScalarPerformance(initial, initial, converged=done)
        name = config.solver.value
        if config.min_iter == 0 and done:
            return psi, SolverPerformance.from_scalar(name, record)
        limit = iteration_limit(config.max_iter, config.min_iter)
        n_outer = (limit + n_sweeps - 1) // n_sweeps
        n_iterations = 0
        for _ in range(n_outer):
            psi = smooth(
                system,
                psi,
                source,
                n_sweeps,
                config.smoother,
                omega=config.omega,
            )
            final = normalised_residual(source - system.amul(psi), factor, norm)
            n_iterations += n_sweeps
            record.final_residual = final
            record.n_iterations = n_iterations
            record.converged = converged(
                final, initial, config.tolerance, config.rel_tol
            )
            if record.converged and n_iterations >= config.min_iter:
                break
        return psi, SolverPerformance.from_scalar(name, record)


def _weighted_jacobi(
    system: LduSystem,
    psi: Float[Tensor, " C"],
    source: Float[Tensor, " C"],
    n_sweeps: int,
    omega: float,
) -> Float[Tensor, " C"]:
    """Add ``omega`` times the Jacobi step on every cell.

    A zero diagonal stays zero under :func:`safe_reciprocal`, so that
    cell is left unchanged.
    """
    if not 0.0 < omega <= 1.0:
        raise ValueError("weightedJacobi omega must lie in (0, 1]")
    values = psi.detach().clone()
    rhs = source.detach()
    inv_diag = safe_reciprocal(system.diag.detach())
    weight = values.new_tensor(omega)
    with torch.no_grad():
        for _ in range(n_sweeps):
            residual = rhs - system.amul(values)
            values = values + weight * inv_diag * residual
    return values
