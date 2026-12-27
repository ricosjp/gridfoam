"""Select and configure the linear solver for an ``FvMatrix``.

``solve`` accepts a typed ``fvSolution`` entry or an injected
``ILinearSolver``.  ``make_solver`` is the only place that both constructs
a Krylov solver and supplies its preconditioner factory.
"""

from __future__ import annotations

from typing import assert_never

from jaxtyping import Float
from torch import Tensor

from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.gamg import GamgSolver
from gridfoam.linalg.interfaces import ILinearSolver, IPreconditionerFactory
from gridfoam.linalg.krylov import PBiCgSolver, PBiCgStabSolver, PcgSolver
from gridfoam.linalg.performance import SolverPerformance
from gridfoam.linalg.preconditioner_factory import PreconditionerFactory
from gridfoam.linalg.pyamg import PyamgSolver
from gridfoam.linalg.smooth import SmoothSolver
from gridfoam.meta.config.fvsolution import (
    GamgSolverConfig,
    KrylovGamgConfig,
    KrylovSolverConfig,
    PyamgSolverConfig,
    SmoothSolverConfig,
    SolverConfig,
)
from gridfoam.meta.enums import SolverGradMode, SolverType


def solve(
    matrix: FvMatrix,
    config: SolverConfig | ILinearSolver,
    psi: Float[Tensor, " C *s"] | None = None,
    *,
    grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
) -> tuple[Float[Tensor, " C *s"], SolverPerformance]:
    """Solve ``A psi = source`` and return the field and the performance.

    Parameters
    ----------
    matrix : FvMatrix
        Volume-integrated operator.  Boundary diagonals stay in
        ``internal_coeffs`` and are added per component.
    config : SolverConfig
        Typed ``fvSolution`` solver entry (Krylov / GAMG / smooth / ...).
    psi : torch.Tensor, optional
        Initial guess, same shape as ``matrix.source``.  The guess is
        not differentiated.
    grad_mode : SolverGradMode, optional
        ``adjoint`` differentiates with one transposed solve and requires
        each differentiated component to converge to absolute
        ``tolerance`` (set ``relTol: 0``) with finite values.
        ``unrolled`` records a Krylov iteration to differentiate a
        truncated solve; the initial guess ``psi`` and preconditioner
        factors stay detached in both modes. GAMG, smoothSolver, and
        PyAMG reject ``unrolled``.

    Returns
    -------
    psi : torch.Tensor
        Solution, same shape as the source.
    performance : SolverPerformance
        Per-component residuals assembled like OpenFOAM's segregated
        ``replace`` loop.  Scalar accessors apply the ``max`` reduce.
    """
    if isinstance(config, ILinearSolver):
        return config.solve(matrix, psi, grad_mode=grad_mode)
    return make_solver(config).solve(matrix, psi, grad_mode=grad_mode)


def make_solver(
    config: SolverConfig,
    *,
    preconditioner_factory: IPreconditionerFactory | None = None,
) -> ILinearSolver:
    """Resolve configuration once, at the solver construction boundary.

    Parameters
    ----------
    config : SolverConfig
        Typed ``fvSolution`` entry for one linear solver.
    preconditioner_factory : IPreconditionerFactory, optional
        Preconditioners of a Krylov solver in place of the configured
        ones; :class:`PreconditionerFactory` reads ``preconditioner``.

    Returns
    -------
    ILinearSolver
        Solver built for ``config``.
    """
    match config:
        case GamgSolverConfig():
            return GamgSolver(config)
        case SmoothSolverConfig():
            return SmoothSolver(config)
        case PyamgSolverConfig():
            return PyamgSolver(config)
        case KrylovSolverConfig() | KrylovGamgConfig():
            factory = (
                PreconditionerFactory()
                if preconditioner_factory is None
                else preconditioner_factory
            )
            return _make_krylov_solver(config, factory)
        case _:
            assert_never(config)


def _make_krylov_solver(
    config: KrylovSolverConfig | KrylovGamgConfig,
    factory: IPreconditionerFactory,
) -> ILinearSolver:
    match config.solver:
        case SolverType.PCG:
            return PcgSolver(config, preconditioner_factory=factory)
        case SolverType.PBICG:
            return PBiCgSolver(config, preconditioner_factory=factory)
        case SolverType.PBICG_STAB:
            return PBiCgStabSolver(config, preconditioner_factory=factory)
        case _:
            assert_never(config.solver)
