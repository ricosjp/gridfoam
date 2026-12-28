"""Residual records and the tests that update them.

One segregated component is a :class:`ScalarPerformance`. A field solve
stores those components on :class:`SolverPerformance`. Residual control
reads the maximum residual across components.

The normalized residual is ``||r|| / norm_factor``. ``norm_factor``
follows OpenFOAM ``lduMatrix::solver::normFactor``: compare ``A psi`` and
the source with the row-sum matrix applied to the mean of ``psi``.
``NORM_SMALL`` (``1e-20``) keeps an exact zero matrix finite. Convergence
is ``final < tolerance``, or ``final < relTol * initial`` when ``relTol``
exceeds that floor.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.linalg.ldu import LduSystem
from gridfoam.meta.enums import NormType
from gridfoam.meta.field_names import FieldName

logger = logging.getLogger(__name__)

NORM_SMALL = 1e-20

_VECTOR_SUFFIXES = ("x", "y", "z")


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

    def as_singular(self) -> ScalarPerformance:
        """Return this record marked as stopped on a singular pivot.

        Returns
        -------
        ScalarPerformance
            The same residuals and count with ``singular`` set.
        """
        return replace(self, singular=True)


@dataclass(frozen=True)
class ResidualMonitor:
    """Convergence test of one scalar solve against its initial residual.

    Attributes
    ----------
    initial : float
        Normalized residual before the first iteration.
    tolerance : float
        Absolute limit of the normalized residual.
    rel_tol : float
        Limit relative to ``initial``, active above ``NORM_SMALL``.
    min_iter : int, optional
        Iterations performed before a converged residual may stop.
    """

    initial: float
    tolerance: float
    rel_tol: float
    min_iter: int = 0

    def met(self, final: float) -> bool:
        """Whether ``final`` meets either tolerance.

        Parameters
        ----------
        final : float
            Normalized residual to test.

        Returns
        -------
        bool
            Result of :func:`converged` against ``initial``.
        """
        return converged(final, self.initial, self.tolerance, self.rel_tol)

    def start(self) -> ScalarPerformance:
        """Record before the first iteration.

        Returns
        -------
        ScalarPerformance
            Initial and final residual ``initial``, zero iterations.
        """
        return self._record(self.initial, 0)

    @property
    def done_at_start(self) -> bool:
        """Whether the solve may return before any iteration."""
        return self.min_iter == 0 and self.met(self.initial)

    def update(self, final: float, n_iterations: int) -> ScalarPerformance:
        """Record after ``n_iterations`` with residual ``final``.

        Parameters
        ----------
        final : float
            Normalized residual after the iteration.
        n_iterations : int
            Iterations performed so far.

        Returns
        -------
        ScalarPerformance
            Record whose ``converged`` is :meth:`met` of ``final``.
        """
        return self._record(final, n_iterations)

    def _record(self, final: float, n_iterations: int) -> ScalarPerformance:
        is_converged = self.met(final)
        stopped_by_rel_tol = is_converged and not (final < self.tolerance)
        return ScalarPerformance(
            self.initial,
            final,
            n_iterations,
            converged=is_converged,
            stopped_by_rel_tol=stopped_by_rel_tol,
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


def converged(
    final: float, initial: float, tolerance: float, rel_tol: float
) -> bool:
    """Whether the residual meets the absolute or the relative tolerance.

    Parameters
    ----------
    final : float
        Residual compared with the two tolerances.
    initial : float
        Residual that scales the relative test.
    tolerance : float
        Absolute limit, which ``final`` must undercut.
    rel_tol : float
        Relative limit, used only when it exceeds ``NORM_SMALL``.

    Returns
    -------
    bool
        True when ``final`` is below ``tolerance``, or below ``rel_tol``
        times ``initial`` once ``rel_tol`` exceeds ``NORM_SMALL``.
    """
    return final < tolerance or (
        rel_tol > NORM_SMALL and final < rel_tol * initial
    )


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


def norm_factor(
    system: LduSystem,
    psi: Float[Tensor, " C"],
    source: Float[Tensor, " C"],
    a_psi: Float[Tensor, " C"],
    norm: NormType,
) -> float:
    """Denominator of a normalized residual.

    Parameters
    ----------
    system : LduSystem
        Scalar system whose row sums define the reference.
    psi : Tensor
        Current solution, shape ``[C]``.
    source : Tensor
        Right-hand side, shape ``[C]``.
    a_psi : Tensor
        Matrix-vector product ``A psi``, shape ``[C]``.
    norm : NormType
        ``L_1``, ``L_2``, or ``L_inf``.

    Returns
    -------
    float
        Denominator used to normalize the residual.
    """
    reference = system.sum_a() * psi.mean()
    return (
        magnitude(a_psi - reference, norm)
        + magnitude(source - reference, norm)
        + NORM_SMALL
    )


def normalized_residual(
    residual: Float[Tensor, " C"], factor: float, norm: NormType
) -> float:
    """``||residual|| / factor`` in ``norm``.

    Parameters
    ----------
    residual : Tensor
        Cell residual, shape ``[C]``.
    factor : float
        Divisor of the residual magnitude.
    norm : NormType
        Selects the ``L_1``, ``L_2``, or ``L_inf`` magnitude.

    Returns
    -------
    float
        Magnitude of ``residual`` divided by ``factor``.
    """
    return magnitude(residual, norm) / factor


def magnitude(field: Float[Tensor, " C"], norm: NormType) -> float:
    """``L_1``, ``L_2``, or ``L_inf`` magnitude of a cell vector.

    Parameters
    ----------
    field : Tensor
        Cell values, shape ``[C]``.
    norm : NormType
        Sums absolute values for ``L_1``, uses Euclidean length for
        ``L_2``, and takes the largest absolute value for ``L_inf``.

    Returns
    -------
    float
        Magnitude of ``field`` under ``norm``.
    """
    match norm:
        case NormType.L_1:
            return float(field.abs().sum().item())
        case NormType.L_2:
            return float(torch.sqrt(torch.dot(field, field)).item())
        case NormType.L_inf:
            return float(field.abs().max().item())
