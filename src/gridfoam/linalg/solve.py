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
    """Solve ``A psi = source`` and report how each component converged.

    Parameters
    ----------
    matrix : FvMatrix
        Volume-integrated system with one row per cell.
    config : SolverConfig or ILinearSolver
        An ``fvSolution`` entry to build a solver from, or an existing
        solver to call directly.
    psi : torch.Tensor, optional
        Initial guess with the same shape as ``matrix.source``. Built-in
        solvers start from zero by default and detach the initial guess.
    grad_mode : SolverGradMode, optional
        ``ADJOINT`` (default) differentiates the converged solution with
        a transposed solve. Set ``relTol: 0`` to avoid stopping before
        the absolute tolerance is met. ``UNROLLED`` differentiates the
        iterations actually run by a Krylov solver.

    Returns
    -------
    psi : torch.Tensor
        Solution of shape ``[C, *s]``, matching ``matrix.source``.
    performance : SolverPerformance
        Residuals and iteration counts report the maximum over components.
        ``converged`` requires every component to converge. ``singular`` and
        ``stopped_by_rel_tol`` are set if any component reports them.

    Raises
    ------
    ValueError
        The initial guess and source have different shapes.
    RuntimeError
        GAMG, smoothSolver or PyAMG receives ``UNROLLED``. In ``ADJOINT``
        mode, a differentiated forward or transposed solve also raises if
        it encounters a singular pivot, produces non-finite values or
        fails to meet the absolute tolerance.
    NotImplementedError
        Backpropagation through an adjoint solve requests higher derivatives.

    Notes
    -----
    Built-in solvers add the boundary diagonal for each component and
    treat preconditioner factors as constants. An injected solver handles
    the initial guess, differentiation and error checks itself.
    """
    if isinstance(config, ILinearSolver):
        return config.solve(matrix, psi, grad_mode=grad_mode)
    return make_solver(config).solve(matrix, psi, grad_mode=grad_mode)


def make_solver(
    config: SolverConfig,
    *,
    preconditioner_factory: IPreconditionerFactory | None = None,
) -> ILinearSolver:
    """Create a reusable linear solver from an ``fvSolution`` entry.

    Parameters
    ----------
    config : SolverConfig
        Settings for a single field or equation.
    preconditioner_factory : IPreconditionerFactory, optional
        Override how Krylov solvers build preconditioners. By default
        ``PreconditionerFactory`` uses the configured ``preconditioner``.
        Other solvers ignore this argument.

    Returns
    -------
    ILinearSolver
        Solver ready to pass to ``solve`` in place of a configuration.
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
