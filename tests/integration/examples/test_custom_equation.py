"""The Poisson equation of ``examples/extending/custom_equation``."""

from __future__ import annotations

from pathlib import Path

from examples.extending.custom_equation.run import run
from tests.helpers.convergence import assert_refinement


class TestNumerics:
    def test_error_falls_at_second_order(self, tmp_path: Path) -> None:
        coarse = run(tmp_path / "coarse", resolution=8)
        fine = run(tmp_path / "fine", resolution=16)
        assert fine.cells.is_file()
        # Second order predicts a fourfold reduction on these small grids.
        assert_refinement(
            coarse.max_error, fine.max_error, min_reduction=3.0, max_error=5e-3
        )
