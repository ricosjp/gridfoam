"""The parabolic inlet sets the face values and the inflow."""

from __future__ import annotations

import math
from pathlib import Path

from examples.extending.boundary_condition.run import run


class TestNumerics:
    def test_parabolic_inlet_fixes_profile_and_conserves_flux(
        self, tmp_path: Path
    ) -> None:
        resolution = 8
        summary = run(tmp_path, resolution=resolution, steps=30)
        # Inlet faces hold the prescribed profile exactly.
        assert summary.face_error < 1e-12
        # phi on the inlet is the profile times the face area ...
        assert math.isclose(
            summary.inlet_flux, summary.face_flux, rel_tol=1e-12
        )
        # ... the midpoint rule of the exact integral, O(1 / N^2) away.
        assert math.isclose(
            summary.inlet_flux,
            summary.exact_flux,
            rel_tol=1.0 / resolution**2,
        )
        # Mass is conserved through the channel.
        assert math.isclose(
            summary.outlet_flux, summary.inlet_flux, rel_tol=1e-5
        )
        # The developed profile reaches the outlet unchanged.
        assert math.isclose(summary.peak_to_bulk, 1.5, abs_tol=0.05)
