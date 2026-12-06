"""The midpoint gradient example replaces ``Gauss linear`` in a full run."""

from __future__ import annotations

from pathlib import Path

from examples.extending.fv_scheme.run import run


class TestNumerics:
    def test_midpoint_gradient_matches_gauss_linear_on_uniform_grid(
        self, tmp_path: Path
    ) -> None:
        summary = run(tmp_path, resolution=8, steps=3)
        # The runner asked the injected factory for its gradients.
        assert summary.gradient_calls > 0
        # Equal weights on a uniform grid: the run matches Gauss linear.
        assert summary.velocity_difference < 1e-10
        # Exact for a linear field away from the walls.
        assert summary.linear_gradient_error < 1e-10
