"""The Poisson equation of ``examples/extending/custom_equation``."""

from __future__ import annotations

from pathlib import Path

from examples.extending.custom_equation.run import run


class TestNumerics:
    def test_error_falls_at_second_order(self, tmp_path: Path) -> None:
        coarse = run(tmp_path / "coarse", resolution=8)
        fine = run(tmp_path / "fine", resolution=16)
        assert fine.cells.is_file()
        # Halving the cell size cuts the error about fourfold.
        assert 3.0 < coarse.max_error / fine.max_error < 5.0
