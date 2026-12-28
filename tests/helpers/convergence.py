"""Accuracy checks for halving the mesh spacing or time step."""

import math


def assert_refinement(
    coarse: float, fine: float, *, min_reduction: float, max_error: float
) -> None:
    """Require both error reduction and an absolute bound on the fine result."""
    assert 0.0 <= coarse < math.inf
    assert 0.0 <= fine <= max_error
    # A fine solution with zero error also satisfies the order requirement.
    assert fine * min_reduction <= coarse
