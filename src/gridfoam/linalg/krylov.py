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

Field solves build their preconditioner through the supplied factory.
GAMG already has a scalar system and a preconditioner on its coarsest
level, so it enters the same recurrence directly.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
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
    normalized_residual,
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
    residual : Tensor
        ``source - A psi``.
    factor : float
        Normalization factor of the residual norm.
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
            normalized_residual(residual, factor, config.norm_type),
            config.tolerance,
            config.rel_tol,
            config.min_iter,
        )
        return cls(config, psi, residual, factor, monitor)

    def iterations(self) -> range:
        """Include the mandatory first sweep in the iteration indices."""
        return range(
            iteration_limit(self.config.max_iter, self.config.min_iter)
        )

    def update(self, residual: Tensor, count: int) -> ScalarPerformance:
        """Record the normalized residual after a full or intermediate step."""
        norm = normalized_residual(residual, self.factor, self.config.norm_type)
        return self.monitor.update(norm, count)

    def singular(self, denominator: Tensor) -> bool:
        """Test the normalized pivot before computing the step length."""
        return is_singular(
            (denominator.abs() / self.factor).item(), self.psi.dtype
        )

    def stops(self, record: ScalarPerformance) -> bool:
        """Stop at zero residual before a zero direction looks singular."""
        return record.final_residual == 0.0 or self.monitor.stops(record)

    def performance(self, record: ScalarPerformance) -> SolverPerformance:
        """Report ``record`` under this solver's name."""
        return SolverPerformance.from_scalar(self.config.solver.value, record)


type _Recurrence = Callable[
    [LduSystem, Tensor, IPreconditioner, _KrylovStart, ScalarPerformance],
    tuple[Tensor, ScalarPerformance],
]


def solve_scalar(
    iterate: _Recurrence,
    config: KrylovConfig,
    system: LduSystem,
    psi: Float[Tensor, " C"],
    source: Float[Tensor, " C"],
    preconditioner: IPreconditioner,
    *,
    grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
) -> tuple[Tensor, SolverPerformance]:
    """Solve one scalar system given its preconditioner directly."""
    start = _KrylovStart.of(config, system, psi, source, grad_mode)
    record = start.monitor.start()
    psi = start.psi
    if not start.stops(record):
        psi, record = iterate(system, source, preconditioner, start, record)
    return psi, start.performance(record)


def pcg(
    system: LduSystem,
    source: Tensor,
    preconditioner: IPreconditioner,
    start: _KrylovStart,
    record: ScalarPerformance,
) -> tuple[Tensor, ScalarPerformance]:
    """Run the PCG recurrence from the initial residual."""
    psi, residual = start.psi, start.residual
    rho = psi.new_zeros(())
    direction = torch.zeros_like(psi)
    for n_iterations in start.iterations():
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
        if start.singular(denominator):
            record = record.as_singular()
            break
        alpha = rho / denominator
        psi = psi + alpha * direction
        residual = residual - alpha * product
        record = start.update(residual, n_iterations + 1)
        if start.stops(record):
            break
    return psi, record


def pbicg(
    system: LduSystem,
    source: Tensor,
    preconditioner: IPreconditioner,
    start: _KrylovStart,
    record: ScalarPerformance,
) -> tuple[Tensor, ScalarPerformance]:
    """Run the PBiCG recurrence from the initial residual."""
    psi, residual = start.psi, start.residual
    transpose_residual = source - system.tmul(psi)
    rho = psi.new_zeros(())
    direction = torch.zeros_like(psi)
    transpose_direction = torch.zeros_like(psi)
    for n_iterations in start.iterations():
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
            transpose_direction = transpose_step + beta * transpose_direction
        product = system.amul(direction)
        transpose_product = system.tmul(transpose_direction)
        denominator = torch.dot(product, transpose_direction)
        if start.singular(denominator):
            record = record.as_singular()
            break
        alpha = rho / denominator
        psi = psi + alpha * direction
        residual = residual - alpha * product
        transpose_residual = transpose_residual - alpha * transpose_product
        record = start.update(residual, n_iterations + 1)
        if start.stops(record):
            break
    return psi, record


def pbicgstab(
    system: LduSystem,
    source: Tensor,
    preconditioner: IPreconditioner,
    start: _KrylovStart,
    record: ScalarPerformance,
) -> tuple[Tensor, ScalarPerformance]:
    """Run the PBiCGStab recurrence from the initial residual."""
    psi, residual = start.psi, start.residual
    initial_residual = residual.clone()
    direction = torch.zeros_like(psi)
    product = torch.zeros_like(psi)
    rho = psi.new_zeros(())
    alpha = psi.new_zeros(())
    omega = psi.new_zeros(())
    for n_iterations in start.iterations():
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
        if start.singular(denominator):
            record = record.as_singular()
            break
        alpha = rho / denominator
        # The first update stands even if the stabilization is singular.
        psi = psi + alpha * preconditioned
        intermediate = residual - alpha * product
        count = n_iterations + 1
        record = start.update(intermediate, count)
        if start.stops(record):
            break
        correction = preconditioner.apply(intermediate)
        search = system.amul(correction)
        search_norm = torch.dot(search, search)
        if is_singular(search_norm.item(), psi.dtype):
            record = record.as_singular()
            break
        omega = torch.dot(search, intermediate) / search_norm
        psi = psi + omega * correction
        residual = intermediate - omega * search
        record = start.update(residual, count)
        if start.stops(record):
            break
    return psi, record


@final
@dataclass(eq=False, repr=False)
class PcgSolver(ILinearSolver):
    """Preconditioned conjugate-gradient solver for symmetric systems."""

    config: KrylovConfig
    preconditioner_factory: IPreconditionerFactory = field(kw_only=True)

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
        """Run this solver with an already constructed preconditioner."""
        return solve_scalar(
            pcg,
            self.config,
            system,
            psi,
            source,
            preconditioner,
            grad_mode=grad_mode,
        )


@final
@dataclass(eq=False, repr=False)
class PBiCgSolver(ILinearSolver):
    """Preconditioned bi-conjugate-gradient solver for asymmetric systems."""

    config: KrylovConfig
    preconditioner_factory: IPreconditionerFactory = field(kw_only=True)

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
        """Run this solver with an already constructed preconditioner."""
        return solve_scalar(
            pbicg,
            self.config,
            system,
            psi,
            source,
            preconditioner,
            grad_mode=grad_mode,
        )


@final
@dataclass(eq=False, repr=False)
class PBiCgStabSolver(ILinearSolver):
    """Stabilized bi-conjugate-gradient solver for asymmetric systems."""

    config: KrylovConfig
    preconditioner_factory: IPreconditionerFactory = field(kw_only=True)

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
        """Run this solver with an already constructed preconditioner."""
        return solve_scalar(
            pbicgstab,
            self.config,
            system,
            psi,
            source,
            preconditioner,
            grad_mode=grad_mode,
        )
