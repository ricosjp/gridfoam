"""The cylinder region selects the right cells and averages over them."""

from __future__ import annotations

import math
from pathlib import Path

from examples.extending.region.run import CylinderRegion, run, selected_volume


class TestNumerics:
    def test_cylinder_selects_cells_in_radius_and_tracks_spin_up(
        self, tmp_path: Path
    ) -> None:
        summary = run(tmp_path, resolution=16, steps=3, radius=0.02)
        assert summary.largest_distance <= 0.02
        # The cylinder is centered on the grid, so the mean x is its axis.
        assert math.isclose(summary.mean_x, 0.05, abs_tol=1e-12)
        # The lid sets the fluid in motion and the speed inside grows.
        speeds = summary.mean_speeds
        assert len(speeds) == 3
        assert 0.0 < speeds[0] < speeds[1] < speeds[2]

    def test_selected_volume_converges_to_the_cylinder(
        self, tmp_path: Path
    ) -> None:
        region = CylinderRegion((0.05, 0.05, 0.0), (0.0, 0.0, 1.0), 0.03)
        exact = math.pi * 0.03**2 * 0.01
        errors = [
            abs(selected_volume(region, tmp_path, resolution=n) - exact) / exact
            for n in (16, 64)
        ]
        assert errors[1] < errors[0]
        assert errors[1] < 0.02
