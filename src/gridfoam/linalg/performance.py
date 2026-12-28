"""Residual records and the tests that update them.

One segregated component is a :class:`ScalarPerformance`. A field solve
stores those components on :class:`SolverPerformance`. Residual control
reads the maximum residual across components.

The monitor compares each normalized residual with its absolute and
relative tolerances. A solve converges when every entry passes. Regional
records are available for pressure and potential solves.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.meta.field_names import FieldName

logger = logging.getLogger(__name__)

NORM_SMALL = 1e-20

_VECTOR_SUFFIXES = ("x", "y", "z")


@dataclass(frozen=True)
class RegionalResidual:
    """Tolerance check for one connected region of the current grid."""

    region_id: int
    initial_residual: float
    final_residual: float
    converged: bool


@dataclass(frozen=True, eq=False)
class _RegionalResiduals:
    """Detached region vectors, ordered by the grid's component labels."""

    initial: Float[Tensor, " R"]
    final: Float[Tensor, " R"]
    limits: Float[Tensor, " R"]

    def rows(self) -> tuple[RegionalResidual, ...]:
        """Transfer the three vectors together only when a report is read."""
        data = torch.stack((self.initial, self.final, self.limits), dim=1)
        return tuple(
            RegionalResidual(index, start, end, end < limit)
            for index, (start, end, limit) in enumerate(data.tolist())
        )


@dataclass(frozen=True)
class ScalarPerformance:
    """Convergence of one scalar component of a linear system.

    Attributes
    ----------
    initial_residual : float
        Normalized residual at the initial guess.
    final_residual : float
        Latest normalized residual, equal to ``initial_residual`` before
        the first iteration.
    n_iterations : int
        Number of iterations completed for this component.
    converged : bool
        The final residual meets the absolute or relative tolerance.
    singular : bool
        The solver encountered a singular pivot.
    stopped_by_rel_tol : bool
        Only the relative tolerance was met. A differentiated adjoint
        solve requires the absolute tolerance as well.
    """

    initial_residual: float
    final_residual: float
    n_iterations: int = 0
    converged: bool = False
    singular: bool = False
    stopped_by_rel_tol: bool = False
    _regions: _RegionalResiduals | None = field(
        default=None, repr=False, compare=False, kw_only=True
    )

    @property
    def regions(self) -> tuple[RegionalResidual, ...]:
        """One row per Poisson region, empty for non-regional solves."""
        return () if self._regions is None else self._regions.rows()

    def as_singular(self) -> ScalarPerformance:
        """Return this record marked as stopped on a singular pivot.

        Returns
        -------
        ScalarPerformance
            The same residuals and count with ``singular`` set.
        """
        return replace(self, singular=True)


@dataclass(frozen=True, eq=False)
class ResidualMonitor:
    """Check each entry against its own initial residual before reducing.

    A global solve supplies a length-one vector. Only solves with a grid
    region mapping expose the entries as regional records. Each residual
    must be strictly below the absolute tolerance or its own relative
    limit. Relative tolerances at or below ``NORM_SMALL`` are disabled.
    """

    initial: Float[Tensor, " R"]
    tolerance: float
    rel_tol: float
    min_iter: int = 0
    report_regions: bool = False

    @cached_property
    def _initial_max(self) -> float:
        return float(self.initial.max().item())

    @cached_property
    def _limits(self) -> Tensor:
        """The larger of the absolute and relative limits for each region."""
        if self.rel_tol > NORM_SMALL:
            return (self.rel_tol * self.initial).clamp_min(self.tolerance)
        return torch.full_like(
            self.initial, self.tolerance, dtype=torch.float64
        )

    def start(self) -> ScalarPerformance:
        """Apply the same stopping rule before the first iteration."""
        return self.update(self.initial, 0)

    def update(
        self, final: Float[Tensor, " R"], n_iterations: int
    ) -> ScalarPerformance:
        """Record the maxima and the result of all paired tolerance tests."""
        if self.rel_tol <= NORM_SMALL:
            # A common absolute tolerance only requires the largest value.
            worst = float(final.max().item())
            passed = worst < self.tolerance
        else:
            # The largest initial and final values can be in different regions.
            met = final < self._limits
            worst, passed = torch.stack((final.max(), met.all())).tolist()
        return ScalarPerformance(
            self._initial_max,
            worst,
            n_iterations,
            converged=bool(passed),
            stopped_by_rel_tol=bool(passed) and worst >= self.tolerance,
            _regions=_RegionalResiduals(self.initial, final, self._limits)
            if self.report_regions
            else None,
        )

    def stops(self, record: ScalarPerformance) -> bool:
        """Whether the loop ends after ``record``.

        Parameters
        ----------
        record : ScalarPerformance
            Latest record of this solve.

        Returns
        -------
        bool
            True once converged after at least ``min_iter`` iterations.
        """
        return record.converged and record.n_iterations >= self.min_iter


@dataclass(frozen=True)
class SolverPerformance:
    """Residual record of one field, with one entry per component.

    Attributes
    ----------
    solver : str
        Solver name recorded in the log.
    components : tuple of ScalarPerformance
        Segregated components, in component order.
    """

    solver: str
    components: tuple[ScalarPerformance, ...]

    def __post_init__(self) -> None:
        if not self.components:
            raise ValueError("a solve needs at least one component")

    @classmethod
    def from_scalar(
        cls, solver: str, result: ScalarPerformance
    ) -> SolverPerformance:
        """Record a scalar field.

        Parameters
        ----------
        solver : str
            Solver name stored on the record.
        result : ScalarPerformance
            Residual of the single component.

        Returns
        -------
        SolverPerformance
            Record that holds ``result`` as its only component.
        """
        return cls(solver, (result,))

    @classmethod
    def combine(
        cls, solver: str, results: Sequence[ScalarPerformance]
    ) -> SolverPerformance:
        """Record segregated components in the given order.

        Parameters
        ----------
        solver : str
            Solver name stored on the record.
        results : Sequence of ScalarPerformance
            Component residuals, kept in the given order.

        Returns
        -------
        SolverPerformance
            Record whose components are ``results``.

        Raises
        ------
        ValueError
            Raised when ``results`` is empty.
        """
        if not results:
            raise ValueError("combine needs at least one component")
        return cls(solver, tuple(results))

    @property
    def n_components(self) -> int:
        """Number of segregated components."""
        return len(self.components)

    @property
    def initial_residual(self) -> float:
        """Largest initial residual."""
        return max(item.initial_residual for item in self.components)

    @property
    def final_residual(self) -> float:
        """Largest final residual."""
        return max(item.final_residual for item in self.components)

    @property
    def n_iterations(self) -> int:
        """Largest iteration count."""
        return max(item.n_iterations for item in self.components)

    @property
    def converged(self) -> bool:
        """Whether every component met its tolerance."""
        return all(item.converged for item in self.components)

    @property
    def singular(self) -> bool:
        """Whether any component hit a zero pivot."""
        return any(item.singular for item in self.components)

    @property
    def stopped_by_rel_tol(self) -> bool:
        """Whether any component stopped only on ``relTol``."""
        return any(item.stopped_by_rel_tol for item in self.components)

    def log(self, name: str) -> None:
        """Log one line per component, then a warning when the solve failed.

        Parameters
        ----------
        name : str
            Field that was solved.
        """
        labels = component_field_names(name, self.n_components)
        for label, result in zip(labels, self.components, strict=True):
            logger.info(
                "%s:  Solving for %s, Initial residual = %g, "
                "Final residual = %g, No Iterations %d",
                self.solver,
                label,
                result.initial_residual,
                result.final_residual,
                result.n_iterations,
            )
        if self.singular:
            logger.warning("%s is singular", name)
        elif not self.converged:
            logger.warning(
                "%s did not converge: Final residual = %g",
                name,
                self.final_residual,
            )


@dataclass(frozen=True)
class SolveRecord:
    """One linear solve and the field it belongs to.

    Attributes
    ----------
    name : FieldName
        Field whose equation was solved.
    performance : SolverPerformance
        Residual record of that solve.
    """

    name: FieldName
    performance: SolverPerformance


type SolveRecords = tuple[SolveRecord, ...]


def component_field_names(field: str, n_components: int) -> tuple[str, ...]:
    """Labels for a segregated residual log.

    A scalar is ``field``. A vector of up to three components is
    ``Ux``, ``Uy``, ``Uz``. A longer unknown is ``field_0``, ``field_1``,
    and so on.

    Parameters
    ----------
    field : str
        Base field name, for example ``U`` or ``p``.
    n_components : int
        Number of segregated components.
    """
    if n_components < 1:
        raise ValueError("n_components must be positive")
    if n_components == 1:
        return (field,)
    if n_components <= len(_VECTOR_SUFFIXES):
        return tuple(
            f"{field}{suffix}" for suffix in _VECTOR_SUFFIXES[:n_components]
        )
    return tuple(f"{field}_{index}" for index in range(n_components))


def is_singular(value: float, dtype: torch.dtype) -> bool:
    """Whether a pivot is smaller than the floating-point tiny value.

    Parameters
    ----------
    value : float
        Pivot compared with the tiny threshold.
    dtype : torch.dtype
        Floating-point type that supplies the tiny threshold.

    Returns
    -------
    bool
        True when ``abs(value)`` is below ``torch.finfo(dtype).tiny``.
    """
    return abs(value) < float(torch.finfo(dtype).tiny)


def iteration_limit(max_iter: int, min_iter: int) -> int:
    """Sweep bound of OpenFOAM's ``do/while`` test.

    Includes one pass when ``maxIter`` is zero, and continues until both
    ``maxIter`` and ``minIter`` are exhausted.

    Parameters
    ----------
    max_iter : int
        Caller value used as ``maxIter``.
    min_iter : int
        Caller value used as ``minIter``.

    Returns
    -------
    int
        Equals ``max(max_iter, min_iter, 1)``.
    """
    return max(max_iter, min_iter, 1)
