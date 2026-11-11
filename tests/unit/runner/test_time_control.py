"""Time-stepping and write schedules of a configured case."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.helpers.grids import make_grid

from gridfoam.algorithm.support.courant import courant_number
from gridfoam.core.fields import FaceField
from gridfoam.meta.config.control import ControlConfig
from gridfoam.runner.time_control import TimeControl, validate_time_control
from gridfoam.utils.dimensions import dimVolumetricFlux


def _control(**overrides: object) -> ControlConfig:
    data: dict[str, object] = {
        "deltaT": 0.1,
        "endTime": 1.0,
        "writeInterval": 1,
        "precision": "float64",
        "output": {"output_dir": Path("out"), "base_name": "case"},
    }
    data.update(overrides)
    return ControlConfig.model_validate(data)


class TestErrorHandling:
    """Invalid schedules are rejected before a mesh is built."""

    @pytest.mark.parametrize(
        ("overrides", "steady", "message"),
        [
            ({"endTime": 0.0}, False, "endTime"),
            ({"endTime": -1.0}, False, "endTime"),
            ({"endTime": float("inf")}, False, "endTime"),
            ({"endTime": float("nan")}, False, "endTime"),
            ({"writeInterval": 1.5}, False, "integer"),
            ({"writeInterval": 2.5}, True, "integer"),
            (
                {"writeControl": "runTime", "writeInterval": 2.5},
                True,
                "integer iteration",
            ),
            (
                {"adjustTimeStep": True, "maxCo": 0.5},
                True,
                "cannot adjust",
            ),
            (
                {"writeControl": "clockTime"},
                False,
                "not supported",
            ),
        ],
        ids=[
            "zero-end",
            "negative-end",
            "inf-end",
            "nan-end",
            "fractional-interval",
            "steady-fractional-interval",
            "steady-run-time-fractional",
            "steady-adjust",
            "unsupported-control",
        ],
    )
    def test_validation_rejects(
        self,
        overrides: dict[str, object],
        steady: bool,
        message: str,
    ) -> None:
        control = _control(**overrides)
        with pytest.raises(ValueError, match=message):
            validate_time_control(control, steady=steady)

    def test_nonfinite_max_co_is_rejected(self) -> None:
        control = _control(adjustTimeStep=True, maxCo=float("inf"))
        with pytest.raises(ValueError, match="maxCo must be finite"):
            validate_time_control(control, steady=False)

    @pytest.mark.parametrize("flux", [False, True], ids=["no-flux", "no-maxco"])
    def test_adjustable_step_needs_flux_and_max_co(self, flux: bool) -> None:
        if flux:
            grid = make_grid()
            phi = FaceField.filled(grid, dimVolumetricFlux, value=0.0)
            control = _control(adjustTimeStep=True, maxCo=0.5)
            clock = TimeControl(control.model_copy(update={"max_co": None}))
        else:
            phi = None
            clock = TimeControl(_control(adjustTimeStep=True, maxCo=0.5))
        with pytest.raises(ValueError, match="requires a flow flux"):
            clock.advance(phi)

    def test_adjust_time_step_requires_max_co(self) -> None:
        with pytest.raises(ValueError, match="requires maxCo"):
            _control(adjustTimeStep=True)

    def test_step_that_cannot_move_time_is_rejected(self) -> None:
        clock = TimeControl(_control(deltaT=1e-30, endTime=1e30))
        clock.time = 1.0
        with pytest.raises(ValueError, match="cannot advance"):
            clock.advance(None)


class TestValidAcceptance:
    """Consistent schedules pass validation unchanged."""

    @pytest.mark.parametrize(
        ("overrides", "steady"),
        [
            ({}, False),
            ({}, True),
            ({"writeControl": "runTime", "writeInterval": 0.25}, False),
            (
                {"writeControl": "adjustableRunTime", "writeInterval": 0.3},
                False,
            ),
            ({"adjustTimeStep": True, "maxCo": 0.5}, False),
        ],
        ids=["transient", "steady", "run-time", "adjustable", "courant"],
    )
    def test_validation_accepts(
        self, overrides: dict[str, object], steady: bool
    ) -> None:
        validate_time_control(_control(**overrides), steady=steady)


class TestNumerics:
    """Step widths, final-step truncation and write times."""

    def test_initial_state_copies_config(self) -> None:
        clock = TimeControl(_control(deltaT=0.2, writeInterval=3))
        assert (clock.index, clock.time) == (0, 0.0)
        assert clock.delta_t == 0.2
        assert clock.next_write == 3

    @pytest.mark.parametrize(
        ("end_time", "delta_t", "widths"),
        [
            (1.0, 0.5, [0.5, 0.5]),
            (1.0, 0.4, [0.4, 0.4, 0.2]),
            (0.3, 1.0, [0.3]),
        ],
        ids=["exact", "short-final", "single-short"],
    )
    def test_final_step_is_shortened(
        self, end_time: float, delta_t: float, widths: list[float]
    ) -> None:
        clock = TimeControl(_control(endTime=end_time, deltaT=delta_t))
        taken = []
        while not clock.finished:
            taken.append(clock.advance(None)[0])
        assert taken == pytest.approx(widths)
        assert clock.time == pytest.approx(end_time)
        assert clock.index == len(widths)

    def test_previous_width_equals_first_step_then_lags(self) -> None:
        clock = TimeControl(_control(endTime=1.0, deltaT=0.4))
        first = clock.advance(None)
        second = clock.advance(None)
        third = clock.advance(None)
        assert first == pytest.approx((0.4, 0.4))
        assert second == pytest.approx((0.4, 0.4))
        assert third == pytest.approx((0.2, 0.4))

    def test_finished_tolerates_rounding(self) -> None:
        clock = TimeControl(_control(endTime=1.0))
        clock.time = 1.0 - 1e-14
        assert clock.finished

    def test_unfinished_before_end(self) -> None:
        assert not TimeControl(_control(endTime=1.0)).finished

    def test_tolerance_scales_with_largest_time(self) -> None:
        clock = TimeControl(_control(endTime=10.0))
        clock.time = 1000.0
        assert clock.tolerance == pytest.approx(1e-9)

    def test_zero_flux_grows_step_by_one_fifth(self) -> None:
        grid = make_grid()
        phi = FaceField.filled(grid, dimVolumetricFlux, value=0.0)
        clock = TimeControl(
            _control(adjustTimeStep=True, maxCo=0.5, deltaT=0.1, endTime=10)
        )
        dt, previous = clock.advance(phi)
        assert dt == pytest.approx(0.12)
        assert previous == pytest.approx(dt)

    def test_large_flux_shrinks_to_target_courant(self) -> None:
        grid = make_grid()
        phi = FaceField.filled(grid, dimVolumetricFlux, value=1.0)
        clock = TimeControl(
            _control(adjustTimeStep=True, maxCo=0.5, deltaT=0.5, endTime=10)
        )
        dt, previous = clock.advance(phi)
        assert dt < 0.5
        assert previous == pytest.approx(dt)
        assert courant_number(phi, dt).maximum == pytest.approx(0.5)

    @pytest.mark.parametrize(
        ("steps", "expected"),
        [
            (3, [False, False, True]),
            (4, [False, False, True, False]),
        ],
        ids=["end", "mid"],
    )
    def test_time_step_write_schedule(
        self, steps: int, expected: list[bool]
    ) -> None:
        clock = TimeControl(_control(deltaT=1.0, endTime=10, writeInterval=3))
        writes = []
        for _ in range(steps):
            clock.advance(None)
            writes.append(clock.should_write(converged=False))
        assert writes == expected

    def test_final_state_is_always_written(self) -> None:
        clock = TimeControl(_control(deltaT=1.0, endTime=2, writeInterval=5))
        clock.advance(None)
        assert not clock.should_write(converged=False)
        clock.advance(None)
        assert clock.should_write(converged=False)

    def test_converged_run_writes_off_schedule(self) -> None:
        clock = TimeControl(_control(deltaT=1.0, endTime=10, writeInterval=5))
        clock.advance(None)
        assert not clock.should_write(converged=False)
        assert clock.should_write(converged=True)

    def test_run_time_write_times_advance(self) -> None:
        control = _control(
            writeControl="runTime", writeInterval=0.25, deltaT=0.1, endTime=1.0
        )
        clock = TimeControl(control)
        written = []
        while not clock.finished:
            clock.advance(None)
            if clock.should_write(converged=False):
                written.append(round(clock.time, 10))
        assert written == [0.3, 0.5, 0.8, 1.0]

    def test_adjustable_run_time_lands_on_write_times(self) -> None:
        control = _control(
            writeControl="adjustableRunTime",
            writeInterval=0.25,
            deltaT=0.1,
            endTime=1.0,
        )
        clock = TimeControl(control)
        written = []
        while not clock.finished:
            clock.advance(None)
            if clock.should_write(converged=False):
                written.append(round(clock.time, 10))
        assert written == [0.25, 0.5, 0.75, 1.0]
