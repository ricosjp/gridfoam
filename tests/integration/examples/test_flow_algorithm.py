"""The frozen-flow driver of ``examples/extending/flow_algorithm``."""

from __future__ import annotations

from pathlib import Path

import pytest
from examples.extending.flow_algorithm.run import run


class TestNumerics:
    def test_tracer_is_carried_by_an_unchanged_flow(
        self, tmp_path: Path
    ) -> None:
        summary = run(tmp_path, resolution=16, steps=10, dt=0.02)
        assert summary.flow_unchanged
        # Only the afterPressure tracer is solved; no momentum or pressure.
        assert summary.solved == ("c",)
        # Before the front reaches the outlet, the tracer volume equals
        # the inflow, up to the small leak of implicit upwinding.
        inflow = summary.inlet_flux * summary.time
        assert summary.inlet_flux == pytest.approx(0.01, rel=1.0e-12)
        assert summary.scalar_volume == pytest.approx(inflow, rel=1.0e-4)
        assert summary.scalar_volume < inflow
