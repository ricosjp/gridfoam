"""OpenFOAM GAMG solver, preconditioner and V-cycle.

Pair agglomeration, Galerkin construction and cached restriction maps live
in :mod:`gridfoam.linalg.agglomeration`. The coarsest level is solved by
PCG/DIC when the fine matrix is symmetric and PBiCGStab/DILU otherwise.
``scaleCorrection`` follows ``matrix.symmetric()`` unless configured.

The GAMG preconditioner applies ``nVcycles`` V-cycles from zero (default 2).
It has no transpose operation: a V-cycle on ``A^T`` is not the transpose
of the V-cycle on ``A``. PBiCG therefore cannot use this preconditioner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import torch
from jaxtyping import Float, Int
from torch import Tensor

from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.agglomeration import (
    CachedAgglomeration as CachedAgglomeration,
)
from gridfoam.linalg.agglomeration import build_levels
from gridfoam.linalg.components import solve_components
from gridfoam.linalg.interfaces import (
    ILinearSolver,
    IPreconditioner,
    IPreconditionerFactory,
)
from gridfoam.linalg.krylov import PBiCgStabSolver, PcgSolver
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.performance import (
    ScalarPerformance,
    SolverPerformance,
    converged,
    iteration_limit,
    norm_factor,
    normalised_residual,
)
from gridfoam.linalg.preconditioner import DicPreconditioner, DiluPreconditioner
from gridfoam.linalg.smooth import smooth
from gridfoam.meta.config.fvsolution import (
    GamgCapableSolver,
    GamgSolverConfig,
    KrylovConfig,
    KrylovSolverConfig,
)
from gridfoam.meta.enums import (
    NormType,
    PreconditionerType,
    SmootherType,
    SolverGradMode,
    SolverType,
)

_COARSEST_MAX_ITER = 1000


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------
@dataclass
class _VCycleControls:
    n_pre: int
    pre_multiplier: int
    max_pre: int
    n_post: int
    post_multiplier: int
    max_post: int
    n_finest: int
    smoother: SmootherType
    omega: float
    tolerance: float
    rel_tol: float
    norm_type: NormType
    symmetric: bool


@dataclass
class _Hierarchy:
    """Fine matrix, coarse matrices, and restriction maps between them."""

    levels: list[LduSystem]
    restrict_maps: list[Int[Tensor, " N"]]
    scale_correction: bool
    controls: _VCycleControls


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
class GamgPreconditioner(IPreconditioner):
    """Geometric-algebraic multigrid preconditioner.

    Applies ``nVcycles`` V-cycles starting from a zero correction
    (OpenFOAM ``GAMG`` preconditioner).
    """

    _config: GamgCapableSolver
    _hierarchy: _Hierarchy

    def __init__(
        self, system: LduSystem, matrix: FvMatrix, config: GamgCapableSolver
    ) -> None:
        self._config = config
        self._hierarchy = _build_hierarchy(system, matrix, config)

    @override
    def apply(self, residual: Float[Tensor, " C"]) -> Float[Tensor, " C"]:
        """Approximately apply ``A^{-1}`` to ``residual``.

        Parameters
        ----------
        residual : Tensor
            Fine-level residual, shape ``[C]``.

        Returns
        -------
        Tensor
            Correction from ``nVcycles`` V-cycles that start at zero.
        """
        return _apply_vcycles(
            self._hierarchy, residual, self._config.gamg.n_v_cycles
        )

    @override
    def apply_transpose(
        self, residual: Float[Tensor, " C"]
    ) -> Float[Tensor, " C"]:
        """Reject a transpose action that the V-cycle does not implement.

        Parameters
        ----------
        residual : Tensor
            Residual the caller asked to precondition, shape ``[C]``.

        Returns
        -------
        Tensor
            Never produced, because the method raises
            ``NotImplementedError``.
        """
        raise NotImplementedError(
            "GAMG does not implement the transpose preconditioner required "
            "by PBiCG; use PBiCGStab or a DILU preconditioner"
        )


class GamgSolver(ILinearSolver):
    """Geometric-agglomerated multigrid solver with cached coarse levels."""

    def __init__(self, config: GamgSolverConfig) -> None:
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
        """Solve one scalar system with geometric-algebraic multigrid.

        Matches OpenFOAM ``GAMGSolver::solve``.

        Parameters
        ----------
        system : LduSystem
            Fine scalar matrix.
        psi : Tensor
            Initial guess, shape ``[C]``, detached and cloned before
            the convergence test.
        source : Tensor
            Scalar right-hand side, shape ``[C]``.
        matrix : FvMatrix
            Field matrix used to build the agglomeration hierarchy.
        grad_mode : SolverGradMode, optional
            Raises ``RuntimeError`` for ``unrolled``, and detaches the
            unknown in every other mode.

        Returns
        -------
        values : Tensor
            Scalar solution, shape ``[C]``.
        performance : SolverPerformance
            Residual record of the V-cycle iteration.
        """
        if grad_mode is SolverGradMode.UNROLLED:
            raise RuntimeError(
                f"{type(self).__name__} cannot differentiate by unrolling"
            )
        config = self.config
        hierarchy = _build_hierarchy(system, matrix, config)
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
        for n_iterations in range(
            1, iteration_limit(config.max_iter, config.min_iter) + 1
        ):
            psi = _vcycle(hierarchy, psi, source, residual)
            product = system.amul(psi)
            residual = source - product
            final = normalised_residual(residual, factor, norm)
            record.final_residual = final
            record.n_iterations = n_iterations
            record.converged = converged(
                final, initial, config.tolerance, config.rel_tol
            )
            if record.converged and n_iterations >= config.min_iter:
                break
        return psi, SolverPerformance.from_scalar(name, record)


def _build_hierarchy(
    system: LduSystem, matrix: FvMatrix, config: GamgCapableSolver
) -> _Hierarchy:
    """Combine agglomerated levels with this solve's V-cycle controls."""
    gamg = config.gamg
    levels, maps = build_levels(system, matrix, gamg)
    symmetric = torch.allclose(system.upper, system.lower)
    scale = (
        symmetric if gamg.scale_correction is None else gamg.scale_correction
    )
    return _Hierarchy(
        levels,
        maps,
        scale,
        _v_cycle_controls(config, symmetric),
    )


def _v_cycle_controls(
    config: GamgCapableSolver, symmetric: bool
) -> _VCycleControls:
    gamg = config.gamg
    return _VCycleControls(
        n_pre=0 if gamg.n_pre_sweeps is None else gamg.n_pre_sweeps,
        pre_multiplier=gamg.pre_sweeps_level_multiplier,
        max_pre=gamg.max_pre_sweeps,
        n_post=2 if gamg.n_post_sweeps is None else gamg.n_post_sweeps,
        post_multiplier=gamg.post_sweeps_level_multiplier,
        max_post=gamg.max_post_sweeps,
        n_finest=(2 if gamg.n_finest_sweeps is None else gamg.n_finest_sweeps),
        smoother=gamg.smoother,
        omega=gamg.omega,
        tolerance=config.tolerance,
        rel_tol=config.rel_tol,
        norm_type=config.norm_type,
        symmetric=symmetric,
    )


# ---------------------------------------------------------------------------
# V-cycle
# ---------------------------------------------------------------------------
def _apply_vcycles(
    hierarchy: _Hierarchy, residual: Float[Tensor, " C"], n_cycles: int
) -> Float[Tensor, " C"]:
    correction = torch.zeros_like(residual)
    current = residual
    for cycle in range(n_cycles):
        correction = _vcycle(hierarchy, correction, residual, current)
        if cycle + 1 < n_cycles:
            current = residual - hierarchy.levels[0].amul(correction)
    return correction


def _vcycle(
    hierarchy: _Hierarchy,
    psi: Float[Tensor, " C"],
    source: Float[Tensor, " C"],
    residual: Float[Tensor, " C"],
) -> Float[Tensor, " C"]:
    levels = hierarchy.levels
    maps = hierarchy.restrict_maps
    controls = hierarchy.controls
    n_coarse = len(maps)
    sources: list[Float[Tensor, " _"]] = [_restrict(residual, maps[0])]
    corrections: list[Float[Tensor, " _"]] = [
        torch.zeros_like(sources[0]) for _ in range(n_coarse)
    ]
    for level in range(n_coarse - 1):
        coarse = levels[level + 1]
        if controls.n_pre:
            sweeps = _level_sweeps(
                controls.n_pre,
                controls.pre_multiplier,
                level,
                controls.max_pre,
            )
            corr = smooth(
                coarse,
                torch.zeros_like(sources[level]),
                sources[level],
                sweeps,
                controls.smoother,
                omega=controls.omega,
            )
            if hierarchy.scale_correction and level < n_coarse - 2:
                corr = _scale_correction(coarse, corr, sources[level])
            corrections[level] = corr
            sources[level] = sources[level] - coarse.amul(corr)
        sources.append(_restrict(sources[level], maps[level + 1]))
        corrections[level + 1] = torch.zeros_like(sources[level + 1])
    corrections[n_coarse - 1] = _solve_coarsest(
        levels[-1], sources[n_coarse - 1], controls
    )
    for level in range(n_coarse - 2, -1, -1):
        coarse = levels[level + 1]
        corr = _prolong(corrections[level + 1], maps[level + 1])
        if hierarchy.scale_correction and level < n_coarse - 2:
            corr = _scale_correction(coarse, corr, sources[level])
        if controls.n_pre:
            corr = corr + corrections[level]
        sweeps = _level_sweeps(
            controls.n_post,
            controls.post_multiplier,
            level,
            controls.max_post,
        )
        corrections[level] = smooth(
            coarse,
            corr,
            sources[level],
            sweeps,
            controls.smoother,
            omega=controls.omega,
        )
    finest = _prolong(corrections[0], maps[0])
    if hierarchy.scale_correction:
        finest = _scale_correction(levels[0], finest, residual)
    return smooth(
        levels[0],
        psi + finest,
        source,
        controls.n_finest,
        controls.smoother,
        omega=controls.omega,
    )


class _CoarsestPreconditionerFactory(IPreconditionerFactory):
    """DIC or DILU for the Krylov solve on the coarsest GAMG level."""

    @override
    def make(
        self, system: LduSystem, matrix: FvMatrix, config: KrylovConfig
    ) -> IPreconditioner:
        """Build the preconditioner stored for ``solve_system``.

        Parameters
        ----------
        system : LduSystem
            Scalar matrix passed to DIC or DILU.
        matrix : FvMatrix
            Field matrix that owns ``system``.
        config : KrylovConfig
            Selects DIC or DILU through ``config.preconditioner``.

        Returns
        -------
        IPreconditioner
            Builds :class:`DicPreconditioner` for DIC and
            :class:`DiluPreconditioner` for DILU.

        Raises
        ------
        ValueError
            Raised when ``config.preconditioner`` is neither DIC nor
            DILU.
        """
        match config.preconditioner:
            case PreconditionerType.DIC:
                return DicPreconditioner(system)
            case PreconditionerType.DILU:
                return DiluPreconditioner(system)
            case _:
                raise ValueError(
                    "the coarsest GAMG level uses DIC or DILU, "
                    f"not {config.preconditioner}"
                )


def _solve_coarsest(
    system: LduSystem, source: Float[Tensor, " C"], controls: _VCycleControls
) -> Float[Tensor, " C"]:
    guess = torch.zeros_like(source)
    factory = _CoarsestPreconditionerFactory()
    config = KrylovSolverConfig(
        solver=SolverType.PCG if controls.symmetric else SolverType.PBICG_STAB,
        preconditioner=(
            PreconditionerType.DIC
            if controls.symmetric
            else PreconditionerType.DILU
        ),
        tolerance=controls.tolerance,
        rel_tol=controls.rel_tol,
        norm_type=controls.norm_type,
        max_iter=_COARSEST_MAX_ITER,
    )
    if controls.symmetric:
        solution, _performance = PcgSolver(
            config, preconditioner_factory=factory
        ).solve_preconditioned(system, guess, source, DicPreconditioner(system))
    else:
        solution, _performance = PBiCgStabSolver(
            config, preconditioner_factory=factory
        ).solve_preconditioned(
            system, guess, source, DiluPreconditioner(system)
        )
    return solution


def _scale_correction(
    system: LduSystem, field: Float[Tensor, " C"], source: Float[Tensor, " C"]
) -> Float[Tensor, " C"]:
    """Rescale a coarse correction to better match the residual."""
    product = system.amul(field)
    numerator = float(torch.dot(field, source).item())
    denominator = float(torch.dot(field, product).item())
    tiny = float(torch.finfo(field.dtype).tiny)
    stable = denominator + tiny if denominator >= 0.0 else denominator - tiny
    factor = numerator / stable
    return factor * field + (source - factor * product) / system.diag


def _restrict(
    field: Float[Tensor, " Fine"], parent: Int[Tensor, " Fine"]
) -> Float[Tensor, " Coarse"]:
    coarse = torch.zeros(
        int(parent.max().item()) + 1,
        dtype=field.dtype,
        device=field.device,
    )
    return coarse.index_add(0, parent, field)


def _prolong(
    field: Float[Tensor, " Coarse"], parent: Int[Tensor, " Fine"]
) -> Float[Tensor, " Fine"]:
    return field[parent]


def _level_sweeps(base: int, multiplier: int, level: int, maximum: int) -> int:
    """Return the number of smoother sweeps on one multigrid level."""
    return min(base + multiplier * level, maximum)
