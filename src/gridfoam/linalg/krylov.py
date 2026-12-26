"""OpenFOAM Krylov solvers on one scalar LDU system.

``PCG`` is the symmetric conjugate gradient.  ``r`` is the residual,
``p`` the search direction, and ``alpha`` and ``beta`` the step weights.
``PBiCG`` keeps the transpose residual ``rt`` and direction ``pt`` and
calls ``preconditionT``.  ``PBiCGStab`` keeps the initial residual as
``r0`` and can return when the intermediate residual ``s`` has already
converged.  The loop bound follows OpenFOAM's
``do/while (++nIterations < maxIter ...)`` test via
:func:`iteration_limit`, including the extra iteration when ``maxIter``
is zero. A zero residual ends the recurrence even before ``minIter``.
``adjoint`` runs sweeps on detached values and differentiates
with one transposed solve.  ``unrolled`` keeps the recurrence in the
autograd graph.  Preconditioner factors stay detached in both modes.

The preconditioner factory is passed into the constructor.  Importing it
here would cycle through GAMG, which solves its coarsest level with these
classes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import final, override

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.core.grid.components import CellComponents
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg._components import solve_components
from gridfoam.linalg._residual import ResidualCheck
from gridfoam.linalg.interfaces import (
    ILinearSolver,
    IPreconditioner,
    IPreconditionerFactory,
)
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.performance import (
    ScalarPerformance,
    SolverPerformance,
    is_singular,
    iteration_limit,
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
    """Initial residual and its OpenFOAM normalization.

    Attributes
    ----------
    config : KrylovConfig
        Solver name, norm type and stopping tolerances.
    psi : Tensor
        Copy of the initial guess that the recurrence updates.
    check : ResidualCheck
        Residual normalization and stopping test.
    """

    config: KrylovConfig
    psi: Float[Tensor, " C"]
    check: ResidualCheck

    @classmethod
    def of(
        cls,
        config: KrylovConfig,
        system: LduSystem,
        psi: Float[Tensor, " C"],
        source: Float[Tensor, " C"],
        grad_mode: SolverGradMode,
        regions: CellComponents | None,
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
        regions : CellComponents or None
            Connected regions to check separately.

        Returns
        -------
        _KrylovStart
            The start of one Krylov solve.
        """
        psi = _initial_unknown(psi, grad_mode)
        check = ResidualCheck.prepare(config, system, psi, source, regions)
        return cls(config, psi, check)

    def stops(self, record: ScalarPerformance) -> bool:
        """Stop at zero residual before a zero direction looks singular."""
        return record.final_residual == 0.0 or self.check.stops(record)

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
            regions=matrix.residual_regions,
            grad_mode=grad_mode,
        )

    def solve_preconditioned(
        self,
        system: LduSystem,
        psi: Float[Tensor, " C"],
        source: Float[Tensor, " C"],
        preconditioner: IPreconditioner,
        *,
        regions: CellComponents | None = None,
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
        regions : CellComponents, optional
            Connected regions to check separately.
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
        start = _KrylovStart.of(config, system, psi, source, grad_mode, regions)
        psi, residual, factor = (
            start.psi,
            start.check.residual,
            start.check.system_factor,
        )
        record = start.check.start()
        if start.stops(record):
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
            record = start.check.update(residual, count)
            if start.stops(record):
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
            regions=matrix.residual_regions,
            grad_mode=grad_mode,
        )

    def solve_preconditioned(
        self,
        system: LduSystem,
        psi: Float[Tensor, " C"],
        source: Float[Tensor, " C"],
        preconditioner: IPreconditioner,
        *,
        regions: CellComponents | None = None,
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
        regions : CellComponents, optional
            Connected regions to check separately.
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
        start = _KrylovStart.of(config, system, psi, source, grad_mode, regions)
        psi, residual, factor = (
            start.psi,
            start.check.residual,
            start.check.system_factor,
        )
        record = start.check.start()
        if start.stops(record):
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
            record = start.check.update(residual, count)
            if start.stops(record):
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
            regions=matrix.residual_regions,
            grad_mode=grad_mode,
        )

    def solve_preconditioned(
        self,
        system: LduSystem,
        psi: Float[Tensor, " C"],
        source: Float[Tensor, " C"],
        preconditioner: IPreconditioner,
        *,
        regions: CellComponents | None = None,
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
        regions : CellComponents, optional
            Connected regions to check separately.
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
        start = _KrylovStart.of(config, system, psi, source, grad_mode, regions)
        psi, residual, factor = (
            start.psi,
            start.check.residual,
            start.check.system_factor,
        )
        record = start.check.start()
        if start.stops(record):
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
            count = n_iterations + 1
            record = start.check.update(intermediate, count)
            if start.stops(record):
                psi = psi + alpha * preconditioned
                return psi, start.performance(record)
            correction = preconditioner.apply(intermediate)
            search = system.amul(correction)
            search_norm = torch.dot(search, search)
            if is_singular(search_norm.item(), psi.dtype):
                psi = psi + alpha * preconditioned
                record = record.as_singular()
                break
            omega = torch.dot(search, intermediate) / search_norm
            psi = psi + alpha * preconditioned + omega * correction
            residual = intermediate - omega * search
            record = start.check.update(residual, count)
            if start.stops(record):
                break
        return psi, start.performance(record)
