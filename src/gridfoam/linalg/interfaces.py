"""Contracts for solving a finite-volume matrix.

A :class:`ILinearSolver` solves one field, one scalar component at a time.
A :class:`IPreconditioner` applies ``M^{-1}`` to one scalar residual.
A :class:`IPreconditionerFactory` builds that preconditioner once the
scalar system exists. A :class:`ISolverProvider` selects the solver,
relaxation, and ``adjustPhi`` setting for a field.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from jaxtyping import Float
from torch import Tensor

from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.performance import SolverPerformance
from gridfoam.meta.config.fvsolution import (
    KrylovConfig,
    RelaxationFactorsConfig,
)
from gridfoam.meta.enums import SolverGradMode


class ILinearSolver(ABC):
    """Solve ``A psi = source`` for one cell field."""

    @abstractmethod
    def solve(
        self,
        matrix: FvMatrix,
        psi: Tensor | None = None,
        *,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    ) -> tuple[Tensor, SolverPerformance]:
        """Return the solution and its residual record.

        Parameters
        ----------
        matrix : FvMatrix
            Volume-integrated system. Boundary diagonals stay in
            ``internal_coeffs``.
        psi : Tensor, optional
            Initial guess, the same shape as ``matrix.source``. ``None``
            starts from zero. The guess is not differentiated.
        grad_mode : SolverGradMode, optional
            ``adjoint`` differentiates with one transposed solve.
            ``unrolled`` records a Krylov iteration.

        Returns
        -------
        values : Tensor
            Solution, the same shape as ``matrix.source``.
        performance : SolverPerformance
            Residuals, iteration counts, and convergence.
        """

    @abstractmethod
    def solve_system(
        self,
        system: LduSystem,
        psi: Tensor,
        source: Tensor,
        matrix: FvMatrix,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    ) -> tuple[Tensor, SolverPerformance]:
        """Solve one scalar component of ``matrix``.

        Parameters
        ----------
        system : LduSystem
            Scalar matrix for this component.
        psi : Tensor
            Initial guess for this component, shape ``(C,)``.
        source : Tensor
            Scalar right-hand side, shape ``(C,)``.
        matrix : FvMatrix
            Field matrix that owns ``system``. A Krylov solver reads it
            when building the preconditioner.
        grad_mode : SolverGradMode, optional
            ``adjoint`` runs on detached values. ``unrolled`` records the
            iteration.

        Returns
        -------
        values : Tensor
            Scalar solution, shape ``(C,)``.
        performance : SolverPerformance
            Residual record of this component.
        """


class IPreconditioner(ABC):
    """Left preconditioner of one scalar LDU system."""

    @abstractmethod
    def apply(self, residual: Float[Tensor, " C"]) -> Float[Tensor, " C"]:
        """Return ``M^{-1} residual``.

        Parameters
        ----------
        residual : Tensor
            Residual of one scalar system, shape ``(C,)``.

        Returns
        -------
        Tensor
            Applies ``M`` inverse to ``residual``.
        """

    @abstractmethod
    def apply_transpose(
        self, residual: Float[Tensor, " C"]
    ) -> Float[Tensor, " C"]:
        """Return ``M^{-T} residual``.

        An implementation with no transpose action raises
        ``NotImplementedError``.

        Parameters
        ----------
        residual : Tensor
            Residual of one scalar system, shape ``(C,)``.

        Returns
        -------
        Tensor
            Applies the transpose of ``M`` inverse to ``residual``.
        """


class IPreconditionerFactory(ABC):
    """Build a preconditioner once a scalar system exists."""

    @abstractmethod
    def make(
        self, system: LduSystem, matrix: FvMatrix, config: KrylovConfig
    ) -> IPreconditioner:
        """Build the preconditioner for one scalar Krylov system.

        Parameters
        ----------
        system : LduSystem
            Scalar system the preconditioner is built from.
        matrix : FvMatrix
            Field matrix that owns ``system``.
        config : KrylovConfig
            Krylov entry that selects the preconditioner.

        Returns
        -------
        IPreconditioner
            Preconditioner for this scalar system.
        """


class ISolverProvider(ABC):
    """Solvers and relaxation selected for named fields."""

    @property
    @abstractmethod
    def relaxation_factors(self) -> RelaxationFactorsConfig:
        """Per-field relaxation factors from ``fvSolution``."""

    @property
    @abstractmethod
    def adjust_phi(self) -> bool:
        """Whether the continuity flux is corrected after the pressure solve."""

    @abstractmethod
    def solver(self, name: str, *, final: bool = False) -> ILinearSolver:
        """Return the solver for ``name``.

        ``final=True`` selects the field's ``Final`` entry when one exists.

        Parameters
        ----------
        name : str
            Field whose solver is selected.
        final : bool, optional
            When true, select that field's ``Final`` entry if one exists.

        Returns
        -------
        ILinearSolver
            Solver selected for ``name``.
        """
