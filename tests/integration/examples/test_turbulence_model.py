"""The mixing-length closure runs inside SIMPLE and shapes ``nut``."""

from __future__ import annotations

from pathlib import Path

from examples.extending.turbulence_model.run import run


class TestNumerics:
    def test_mixing_length_nut_is_symmetric_and_raises_pressure_drop(
        self, tmp_path: Path
    ) -> None:
        summary = run(tmp_path, resolution=8, steps=30)
        nut = summary.nut
        half = len(nut) // 2
        # The eddy viscosity is positive and symmetric about the centerline.
        assert min(nut) > 0.0
        for lower, upper in zip(nut, reversed(nut), strict=True):
            assert abs(lower - upper) <= 1e-6 * max(nut)
        # It rises off the wall, where l_m = kappa y is short ...
        assert nut[0] < max(nut[:half])
        # ... and dips at the centerline, where |S| vanishes.
        assert nut[half - 1] < 0.5 * max(nut[:half])
        # nuEff >= nu raises the wall friction over the laminar run.
        assert summary.pressure_drop > 1.05 * summary.laminar_pressure_drop
