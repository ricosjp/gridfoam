"""OpenFOAM Krylov solvers on one scalar LDU system.

``PCG`` is the symmetric conjugate gradient.  ``r`` is the residual,
``p`` the search direction, and ``alpha`` and ``beta`` the step weights.
``PBiCG`` keeps the transpose residual ``rt`` and direction ``pt`` and
calls ``preconditionT``.  ``PBiCGStab`` keeps the initial residual as
``r0`` and can return when the intermediate residual ``s`` has already
converged.  The loop bound follows OpenFOAM's
``do/while (++nIterations < maxIter ...)`` test via
:func:`iteration_limit`, including the extra iteration when ``maxIter``
is zero.  ``adjoint`` runs sweeps on detached values and differentiates
with one transposed solve.  ``unrolled`` keeps the recurrence in the
autograd graph.  Preconditioner factors stay detached in both modes.

The preconditioner factory is passed into the constructor.  Importing it
here would cycle through GAMG, which solves its coarsest level with these
classes.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import final, override

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg._components import solve_components
from gridfoam.linalg.interfaces import (
    ILinearSolver,
    IPreconditioner,
    IPreconditionerFactory,
)
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.performance import (
    ResidualMonitor,
    ScalarPerformance,
    SolverPerformance,
    is_singular,
    iteration_limit,
    norm_factor,
    normalised_residual,
)
from gridfoam.meta.config.fvsolution import KrylovConfig
from gridfoam.meta.enums import SolverGradMode


def _initial_unknown(
    psi: Float[Tensor, " C"], grad_mode: SolverGradMode
) -> Float[Tensor, " C"]:
    """Copy ``psi`` for the Krylov recurrence.

    ``unrolled`` keeps the autograd graph. ``adjoint`` detaches the copy.
    """
    if grad_mode is SolverGradMode.UNROLLED:
        return psi.clone()
    return psi.detach().clone()


@final
@dataclass(frozen=True)
class _KrylovStart:
    """Initial residual and its OpenFOAM normalisation.

    Attributes
    ----------
    config : KrylovConfig
        Solver name, norm type and stopping tolerances.
    psi : Tensor
        Copy of the initial guess that the recurrence updates.
    residual : Tensor
        ``source - A psi``.
    factor : float
        Normalisation factor of the residual norm.
    monitor : ResidualMonitor
        Stopping test seeded with the initial residual.
    """

    config: KrylovConfig
    psi: Float[Tensor, " C"]
    residual: Float[Tensor, " C"]
    factor: float
    monitor: ResidualMonitor

    @classmethod
    def of(
        cls,
        config: KrylovConfig,
        system: LduSystem,
        psi: Float[Tensor, " C"],
        source: Float[Tensor, " C"],
        grad_mode: SolverGradMode,
    ) -> _KrylovStart:
        """Evaluate the initial residual of ``system`` at ``psi``.

        Parameters
        ----------
        config : KrylovConfig
            Solver settings.
        system : LduSystem
            Scalar operator.
        psi : Tensor
            Initial guess, copied by :func:`_initial_unknown`.
        source : Tensor
            Scalar right-hand side.
        grad_mode : SolverGradMode
            Whether the copy stays on the autograd graph.

        Returns
        -------
        _KrylovStart
            The start of one Krylov solve.
        """
        psi = _initial_unknown(psi, grad_mode)
        ax = system.amul(psi)
        residual = source - ax
        factor = norm_factor(system, psi, source, ax, config.norm_type)
        monitor = ResidualMonitor(
            normalised_residual(residual, factor, config.norm_type),
            config.tolerance,
            config.rel_tol,
            config.min_iter,
        )
        return cls(config, psi, residual, factor, monitor)

    def normalised(self, residual: Float[Tensor, " C"]) -> float:
        """Normalised norm of ``residual``, as reported by OpenFOAM."""
        return normalised_residual(residual, self.factor, self.config.norm_type)

    def performance(self, record: ScalarPerformance) -> SolverPerformance:
        """Report ``record`` under this solver's name."""
        return SolverPerformance.from_scalar(self.config.solver.value, record)


@final
class PcgSolver(ILinearSolver):
    """Preconditioned conjugate-gradient solver for symmetric systems."""

    def __init__(
        self,
        config: KrylovConfig,
        *,
        preconditioner_factory: IPreconditionerFactory,
    ) -> None:
        self.config = config
        self.preconditioner_factory = preconditioner_factory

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
        """Build this system's preconditioner and run one PCG solve.

        Parameters
        ----------
        system : LduSystem
            Scalar matrix passed to PCG and to the factory.
        psi : Tensor
            Initial guess for this component, shape ``[C]``.
        source : Tensor
            Scalar right-hand side, shape ``[C]``.
        matrix : FvMatrix
            Field matrix passed to the preconditioner factory.
        grad_mode : SolverGradMode, optional
            Clones a detached unknown for ``adjoint``, and keeps a clone
            on the autograd graph for ``unrolled``.

        Returns
        -------
        values : Tensor
            Scalar solution, shape ``[C]``.
        performance : SolverPerformance
            Residual record of this PCG solve.
        """
        return self.solve_preconditioned(
            system,
            psi,
            source,
            self.preconditioner_factory.make(system, matrix, self.config),
            grad_mode=grad_mode,
        )

    def solve_preconditioned(
        self,
        system: LduSystem,
        psi: Float[Tensor, " C"],
        source: Float[Tensor, " C"],
        preconditioner: IPreconditioner,
        *,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    ) -> tuple[Float[Tensor, " C"], SolverPerformance]:
        """Match OpenFOAM ``PCG::scalarSolve``.

        Parameters
        ----------
        system : LduSystem
            Scalar operator whose products use ``amul``.
        psi : Tensor
            Initial guess, shape ``[C]``.
        source : Tensor
            Scalar right-hand side, shape ``[C]``.
        preconditioner : IPreconditioner
            Applied to the residual on each iteration.
        grad_mode : SolverGradMode, optional
            Clones a detached unknown for ``adjoint``, and keeps a clone
            on the autograd graph for ``unrolled``.

        Returns
        -------
        values : Tensor
            Scalar solution, shape ``[C]``.
        performance : SolverPerformance
            Residual record of this PCG solve.
        """
        config = self.config
        start = _KrylovStart.of(config, system, psi, source, grad_mode)
        psi, residual, factor = start.psi, start.residual, start.factor
        monitor = start.monitor
        record = monitor.start()
        if monitor.done_at_start:
            return psi, start.performance(record)
        rho = psi.new_zeros(())
        direction = torch.zeros_like(psi)
        for n_iterations in range(
            iteration_limit(config.max_iter, config.min_iter)
        ):
            rho_old = rho
            step = preconditioner.apply(residual)
            rho = torch.dot(step, residual)
            if n_iterations == 0:
                direction = step
            else:
                beta = rho / rho_old
                direction = step + beta * direction
            product = system.amul(direction)
            denominator = torch.dot(product, direction)
            if is_singular((denominator.abs() / factor).item(), psi.dtype):
                record = record.as_singular()
                break
            alpha = rho / denominator
            psi = psi + alpha * direction
            residual = residual - alpha * product
            count = n_iterations + 1
            final = start.normalised(residual)
            record = monitor.update(final, count)
            if monitor.stops(record):
                break
        return psi, start.performance(record)


@final
class PBiCgSolver(ILinearSolver):
    """Preconditioned bi-conjugate-gradient solver for asymmetric systems."""

    def __init__(
        self,
        config: KrylovConfig,
        *,
        preconditioner_factory: IPreconditionerFactory,
    ) -> None:
        self.config = config
        self.preconditioner_factory = preconditioner_factory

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
        """Build this system's preconditioner and run one PBiCG solve.

        Parameters
        ----------
        system : LduSystem
            Scalar matrix passed to PBiCG and to the factory.
        psi : Tensor
            Initial guess for this component, shape ``[C]``.
        source : Tensor
            Scalar right-hand side, shape ``[C]``.
        matrix : FvMatrix
            Field matrix passed to the preconditioner factory.
        grad_mode : SolverGradMode, optional
            Clones a detached unknown for ``adjoint``, and keeps a clone
            on the autograd graph for ``unrolled``.

        Returns
        -------
        values : Tensor
            Scalar solution, shape ``[C]``.
        performance : SolverPerformance
            Residual record of this PBiCG solve.
        """
        return self.solve_preconditioned(
            system,
            psi,
            source,
            self.preconditioner_factory.make(system, matrix, self.config),
            grad_mode=grad_mode,
        )

    def solve_preconditioned(
        self,
        system: LduSystem,
        psi: Float[Tensor, " C"],
        source: Float[Tensor, " C"],
        preconditioner: IPreconditioner,
        *,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    ) -> tuple[Float[Tensor, " C"], SolverPerformance]:
        """Match OpenFOAM ``PBiCG::scalarSolve``.

        Parameters
        ----------
        system : LduSystem
            Scalar operator whose products use ``amul`` and ``tmul``.
        psi : Tensor
            Initial guess, shape ``[C]``.
        source : Tensor
            Scalar right-hand side, shape ``[C]``.
        preconditioner : IPreconditioner
            Applied to the residual and, transposed, to the transpose
            residual.
        grad_mode : SolverGradMode, optional
            Clones a detached unknown for ``adjoint``, and keeps a clone
            on the autograd graph for ``unrolled``.

        Returns
        -------
        values : Tensor
            Scalar solution, shape ``[C]``.
        performance : SolverPerformance
            Residual record of this PBiCG solve.
        """
        config = self.config
        start = _KrylovStart.of(config, system, psi, source, grad_mode)
        psi, residual, factor = start.psi, start.residual, start.factor
        monitor = start.monitor
        record = monitor.start()
        if monitor.done_at_start:
            return psi, start.performance(record)
        transpose_residual = source - system.tmul(psi)
        rho = psi.new_zeros(())
        direction = torch.zeros_like(psi)
        transpose_direction = torch.zeros_like(psi)
        for n_iterations in range(
            iteration_limit(config.max_iter, config.min_iter)
        ):
            rho_old = rho
            step = preconditioner.apply(residual)
            transpose_step = preconditioner.apply_transpose(transpose_residual)
            rho = torch.dot(step, transpose_residual)
            if n_iterations == 0:
                direction = step
                transpose_direction = transpose_step
            else:
                beta = rho / rho_old
                direction = step + beta * direction
                transpose_direction = (
                    transpose_step + beta * transpose_direction
                )
            product = system.amul(direction)
            transpose_product = system.tmul(transpose_direction)
            denominator = torch.dot(product, transpose_direction)
            if is_singular((denominator.abs() / factor).item(), psi.dtype):
                record = record.as_singular()
                break
            alpha = rho / denominator
            psi = psi + alpha * direction
            residual = residual - alpha * product
            transpose_residual = transpose_residual - alpha * transpose_product
            count = n_iterations + 1
            final = start.normalised(residual)
            record = monitor.update(final, count)
            if monitor.stops(record):
                break
        return psi, start.performance(record)


@final
class PBiCgStabSolver(ILinearSolver):
    """Stabilized bi-conjugate-gradient solver for asymmetric systems."""

    def __init__(
        self,
        config: KrylovConfig,
        *,
        preconditioner_factory: IPreconditionerFactory,
    ) -> None:
        self.config = config
        self.preconditioner_factory = preconditioner_factory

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
        """Build this system's preconditioner and run one PBiCGStab solve.

        Parameters
        ----------
        system : LduSystem
            Scalar matrix passed to PBiCGStab and to the factory.
        psi : Tensor
            Initial guess for this component, shape ``[C]``.
        source : Tensor
            Scalar right-hand side, shape ``[C]``.
        matrix : FvMatrix
            Field matrix passed to the preconditioner factory.
        grad_mode : SolverGradMode, optional
            Clones a detached unknown for ``adjoint``, and keeps a clone
            on the autograd graph for ``unrolled``.

        Returns
        -------
        values : Tensor
            Scalar solution, shape ``[C]``.
        performance : SolverPerformance
            Residual record of this PBiCGStab solve.
        """
        return self.solve_preconditioned(
            system,
            psi,
            source,
            self.preconditioner_factory.make(system, matrix, self.config),
            grad_mode=grad_mode,
        )

    def solve_preconditioned(
        self,
        system: LduSystem,
        psi: Float[Tensor, " C"],
        source: Float[Tensor, " C"],
        preconditioner: IPreconditioner,
        *,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    ) -> tuple[Float[Tensor, " C"], SolverPerformance]:
        """Match OpenFOAM ``PBiCGStab::scalarSolve``.

        Parameters
        ----------
        system : LduSystem
            Scalar operator whose products use ``amul``.
        psi : Tensor
            Initial guess, shape ``[C]``.
        source : Tensor
            Scalar right-hand side, shape ``[C]``.
        preconditioner : IPreconditioner
            Applied to the search direction and the intermediate residual.
        grad_mode : SolverGradMode, optional
            Clones a detached unknown for ``adjoint``, and keeps a clone
            on the autograd graph for ``unrolled``.

        Returns
        -------
        values : Tensor
            Scalar solution, shape ``[C]``.
        performance : SolverPerformance
            Residual record of this PBiCGStab solve.
        """
        config = self.config
        start = _KrylovStart.of(config, system, psi, source, grad_mode)
        psi, residual, factor = start.psi, start.residual, start.factor
        monitor = start.monitor
        record = monitor.start()
        if monitor.done_at_start:
            return psi, start.performance(record)
        initial_residual = residual.clone()
        direction = torch.zeros_like(psi)
        product = torch.zeros_like(psi)
        rho = psi.new_zeros(())
        alpha = psi.new_zeros(())
        omega = psi.new_zeros(())
        for n_iterations in range(
            iteration_limit(config.max_iter, config.min_iter)
        ):
            rho_old = rho
            rho = torch.dot(initial_residual, residual)
            if is_singular(rho.abs().item(), psi.dtype):
                record = record.as_singular()
                break
            if n_iterations == 0:
                direction = residual
            else:
                if is_singular(omega.abs().item(), psi.dtype):
                    record = record.as_singular()
                    break
                beta = (rho / rho_old) * (alpha / omega)
                direction = residual + beta * (direction - omega * product)
            preconditioned = preconditioner.apply(direction)
            product = system.amul(preconditioned)
            denominator = torch.dot(initial_residual, product)
            if is_singular((denominator.abs() / factor).item(), psi.dtype):
                record = record.as_singular()
                break
            alpha = rho / denominator
            intermediate = residual - alpha * product
            final = start.normalised(intermediate)
            # An exact solution has no remaining search direction, even when
            # minIter asks for more iterations. Never divide by its zero norm.
            early = n_iterations + 1 >= config.min_iter or final == 0.0
            if early and monitor.met(final):
                psi = psi + alpha * preconditioned
                record = monitor.update(final, n_iterations + 1)
                return psi, start.performance(record)
            correction = preconditioner.apply(intermediate)
            search = system.amul(correction)
            search_norm = torch.dot(search, search)
            if is_singular(search_norm.item(), psi.dtype):
                psi = psi + alpha * preconditioned
                record = replace(
                    record,
                    final_residual=final,
                    n_iterations=n_iterations + 1,
                    singular=True,
                )
                break
            omega = torch.dot(search, intermediate) / search_norm
            psi = psi + alpha * preconditioned + omega * correction
            residual = intermediate - omega * search
            count = n_iterations + 1
            final = start.normalised(residual)
            record = monitor.update(final, count)
            if monitor.stops(record):
                break
        return psi, start.performance(record)
