"""Time-step validation and the truncated step count."""

from __future__ import annotations

import pytest

from gridfoam.meta.config.control import ControlConfig
from gridfoam.meta.enums import PrecisionType, WriteControl


def _control(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "deltaT": 1.0,
        "endTime": 1.0,
        "writeInterval": 1.0,
        "precision": "float64",
        "output": {"output_dir": "outputs", "base_name": "run"},
    }
    data.update(overrides)
    return data


class TestErrorHandling:
    """Invalid times, write schedules and Courant control."""

    @pytest.mark.parametrize(
        ("key", "hint"),
        [
            ("overwriteFile", "overwrite_file"),
            ("debug_faces", "extra_forbidden"),
        ],
    )
    def test_unknown_output_option(self, key: str, hint: str) -> None:
        output = {"output_dir": "out", "base_name": "test", key: False}
        with pytest.raises(ValueError, match=hint):
            ControlConfig.model_validate(_control(output=output))

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"deltaT": 0.0}, "greater than 0"),
            ({"deltaT": -0.1}, "greater than 0"),
            ({"writeInterval": 0.0}, "greater than 0"),
            ({"maxCo": 0.0}, "greater than 0"),
            ({"adjustTimeStep": True}, "adjustTimeStep requires maxCo"),
            ({"endTime": 0.0}, "greater than 0"),
            ({"endTime": -1.0}, "greater than 0"),
            ({"endTime": float("inf")}, "finite"),
            ({"endTime": float("nan")}, "finite"),
            ({"deltaT": float("inf")}, "finite"),
            ({"maxCo": float("inf")}, "finite"),
            ({"writeInterval": 1.5}, "timeStep writeInterval must be an int"),
            ({"writeControl": "clockTime"}, "writeControl"),
        ],
    )
    def test_rejects_invalid_time_or_write_control(
        self, overrides: dict[str, object], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            ControlConfig.model_validate(_control(**overrides))


class TestNumerics:
    """Parsed write controls and ``endTime / deltaT``."""

    @pytest.mark.parametrize(
        ("end_time", "delta_t", "steps"),
        [(1.5, 0.4, 3), (1.0, 1.0, 1), (0.5, 1.0, 0)],
    )
    def test_n_steps_truncates_toward_zero(
        self, end_time: float, delta_t: float, steps: int
    ) -> None:
        config = ControlConfig.model_validate(
            _control(endTime=end_time, deltaT=delta_t)
        )
        assert config.n_steps == steps

    def test_adjustable_write_and_courant_limit_are_parsed(self) -> None:
        config = ControlConfig.model_validate(
            _control(
                writeControl="adjustableRunTime",
                adjustTimeStep=True,
                maxCo=0.5,
                precision="float32",
            )
        )
        assert config.write_control is WriteControl.ADJUSTABLE_RUN_TIME
        assert config.adjust_time_step is True
        assert config.max_co == pytest.approx(0.5)
        assert config.precision is PrecisionType.FLOAT32
