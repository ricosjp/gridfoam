"""The Neumann preconditioner example solves the cavity pressure with PCG."""

from __future__ import annotations

from pathlib import Path

from examples.extending.linear_solver.run import run


class TestNumerics:
    def test_neumann_series_needs_fewer_iterations(
        self, tmp_path: Path
    ) -> None:
        summary = run(tmp_path, resolution=16, steps=3, order=2)
        assert summary.diagonal.pressure_converged
        assert summary.neumann.pressure_converged
        assert (
            summary.neumann.pressure_iterations
            < summary.diagonal.pressure_iterations
        )
        # Non-final pressure solves stop at relTol 0.05, so the two runs
        # agree to that solve tolerance, not to round-off; the lid moves
        # at 1 m/s.
        assert summary.velocity_difference < 1e-3
