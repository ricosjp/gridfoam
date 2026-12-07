"""The age-of-air module of ``examples/extending/physics_module``."""

from __future__ import annotations

from pathlib import Path

import pytest
from examples.extending.physics_module.run import run


class TestNumerics:
    def test_age_grows_downstream_and_is_bounded_by_time(
        self, tmp_path: Path
    ) -> None:
        summary = run(tmp_path, resolution=16, steps=10, dt=0.02)
        t = summary.time
        ages = summary.centerline_age
        assert summary.min_age >= 0.0
        assert summary.max_age <= t * (1.0 + 1.0e-3)
        assert all(
            a <= b + 1.0e-12 for a, b in zip(ages[:-1], ages[1:], strict=True)
        )
        # Fresh air from the inlet is younger than the elapsed time ...
        assert ages[0] < 0.5 * t
        # ... and air it has not reached yet has aged by exactly t.
        assert ages[-1] == pytest.approx(t, rel=1.0e-3)
