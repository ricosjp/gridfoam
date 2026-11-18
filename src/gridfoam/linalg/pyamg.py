"""``PyAMG`` algebraic multigrid for one scalar LDU system.

This is not an OpenFOAM solver.  The matrix is handed to
``pyamg.ruge_stuben_solver`` as CSR, and the reported residual uses
``SolverConfig.normType``.  PyAMG's own tolerance is the relative
residual ``||r|| / ||b||``, so the two tests are not the same number.
"""

from __future__ import annotations

from typing import override

import numpy as np
import pyamg
import scipy.sparse as sp
import torch
from jaxtyping import Float, Int
from torch import Tensor

from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg._components import solve_components
from gridfoam.linalg.interfaces import ILinearSolver
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.performance import (
    ScalarPerformance,
    SolverPerformance,
    converged,
    norm_factor,
    normalised_residual,
)
from gridfoam.meta.config.fvsolution import PyamgSolverConfig
from gridfoam.meta.enums import SolverGradMode


class PyamgSolver(ILinearSolver):
    """CPU algebraic multigrid solver backed by PyAMG."""

    def __init__(self, config: PyamgSolverConfig) -> None:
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
        """Solve one component with Ruge–Stuben AMG.

        Parameters
        ----------
        system : LduSystem
            Scalar matrix converted to CSR when PyAMG is called.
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
            Residual record in ``config.norm_type``.
        """
        if grad_mode is SolverGradMode.UNROLLED:
            raise RuntimeError(
                f"{type(self).__name__} cannot differentiate by unrolling"
            )
        config = self.config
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
        iterations = 0

        def _count(_iterate: np.ndarray) -> None:
            nonlocal iterations
            iterations += 1

        solved = np.asarray(
            pyamg.ruge_stuben_solver(_csr(system)).solve(
                source.detach().cpu().numpy().astype(np.float64, copy=False),
                x0=psi.detach().cpu().numpy().astype(np.float64, copy=False),
                tol=config.tolerance,
                maxiter=max(config.max_iter, 1),
                callback=_count,
            ),
            dtype=np.float64,
        )
        psi = torch.tensor(solved, dtype=psi.dtype, device=psi.device)
        final = normalised_residual(source - system.amul(psi), factor, norm)
        record.final_residual = final
        record.n_iterations = iterations
        record.converged = converged(
            final, initial, config.tolerance, config.rel_tol
        )
        return psi, SolverPerformance.from_scalar(name, record)


def _csr(system: LduSystem) -> sp.csr_array:
    """CSR whose matvec matches ``Amul``.

    PyAMG accepts a SciPy sparse array, so this is the host copy.
    """
    n_cells = system.n_cells
    diagonal = np.arange(n_cells, dtype=np.int32)
    upper_addr = _host_index(system.upper_addr)
    lower_addr = _host_index(system.lower_addr)
    rows = np.concatenate((diagonal, upper_addr, lower_addr))
    cols = np.concatenate((diagonal, lower_addr, upper_addr))
    data = np.concatenate(
        (
            _host_float(system.diag),
            _host_float(system.lower),
            _host_float(system.upper),
        )
    )
    coo = sp.coo_array((data, (rows, cols)), shape=(n_cells, n_cells))
    return coo.tocsr()


def _host_index(values: Int[Tensor, " N"]) -> np.ndarray:
    """Host indices in the ``int32`` dtype PyAMG's kernels accept."""
    return np.ascontiguousarray(values.detach().cpu().numpy(), dtype=np.int32)


def _host_float(values: Float[Tensor, " N"]) -> np.ndarray:
    return np.ascontiguousarray(values.detach().cpu().numpy(), dtype=np.float64)
