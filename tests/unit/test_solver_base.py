"""Convergence is a strict absolute or relative residual test.

``converged`` stops when ``final < tolerance``, or when ``rel_tol`` is
above the floor and ``final < rel_tol * initial``. Equality does not
pass. Scalar ``SolverPerformance`` properties reduce components with
``max``, except ``converged`` (every component) and ``singular`` (any
component).
"""

from __future__ import annotations

from gridfoam.linalg.performance import (
    NORM_SMALL,
    ScalarPerformance,
    SolverPerformance,
    converged,
)


def test_converged_uses_the_looser_strict_bound() -> None:
    """The stop test is the larger of the absolute and relative bounds."""
    # rel_tol * initial is the larger bound.
    assert not converged(1e-5, 10.0, 1e-8, 1e-6)
    assert converged(9.9e-6, 10.0, 1e-8, 1e-6)
    # tolerance is the larger bound.
    assert not converged(1e-4, 1.0, 1e-4, 1e-8)
    assert converged(9e-5, 1.0, 1e-4, 1e-8)


def test_converged_is_strict_and_ignores_a_tiny_relative_tolerance() -> None:
    """Equality misses, and ``rel_tol`` at the floor does not apply."""
    assert not converged(0.15, 1.0, 0.1, 0.1)
    assert not converged(0.1, 1.0, 0.1, 0.1)
    assert converged(0.09, 1.0, 0.1, 0.1)
    assert not converged(1e-7, 1.0, 1e-8, NORM_SMALL)
    assert converged(1e-7, 1.0, 1e-8, 1e-6)


def test_solver_performance_reduces_components_with_max() -> None:
    """Field-level residuals and counts are the maxima across components."""
    performance = SolverPerformance.combine(
        "PCG",
        (
            ScalarPerformance(1.0, 0.2, 2, True, False),
            ScalarPerformance(3.0, 0.1, 4, False, True),
        ),
    )
    assert performance.initial_residual == 3.0
    assert performance.final_residual == 0.2
    assert performance.n_iterations == 4
    assert performance.converged is False
    assert performance.singular is True
