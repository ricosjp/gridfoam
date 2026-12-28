"""Time stepping, output and simulation-control settings."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping

from pydantic import BaseModel, Field, model_validator

from gridfoam.meta.config.base import OpenFoamModel
from gridfoam.meta.enums import PrecisionType, WriteControl


# ---------------------------------------------------------------------------
# ControlDict configuration
# ---------------------------------------------------------------------------
class OutputConfig(BaseModel, frozen=True, extra="forbid"):
    """Output paths and switches for VTK and optional debug face data."""

    output_dir: pathlib.Path
    base_name: str
    overwrite_file: bool = True
    debug_face: bool = False
    export_field_names: list[str] = Field(default=["U", "p"])

    @model_validator(mode="before")
    @classmethod
    def _check_overwrite_key(cls, value: object) -> object:
        if isinstance(value, Mapping) and "overwriteFile" in value:
            raise ValueError("use overwrite_file in place of overwriteFile")
        return value


class ControlConfig(OpenFoamModel, frozen=True):
    """Control the run length and output schedule under ``simulator.control``.

    Attributes
    ----------
    delta_t : float
        Initial time step (``deltaT``). SIMPLE counts iterations with
        ``deltaT: 1``.
    end_time : float
        Stop time (``endTime``) or an integer iteration limit for SIMPLE.
    write_control : WriteControl
        ``writeControl`` selects a step count (``timeStep``) or elapsed
        simulation time (``runTime`` or ``adjustableRunTime``). The latter
        can shorten a step to reach a scheduled write.
    write_interval : float
        Spacing between samples (``writeInterval``) in the selected units.
        Use a whole number for ``timeStep`` or SIMPLE.
    adjust_time_step : bool
        Adapt the step to the Courant number (``adjustTimeStep``).
    max_co : float or None
        Courant number limit (``maxCo``) required for adaptive steps.
    output : OutputConfig
        Archive location, dataset names and field selection.
    precision : PrecisionType
        Floating-point precision for the grid and fields.
    """

    delta_t: float = Field(alias="deltaT", gt=0, allow_inf_nan=False)
    end_time: float = Field(alias="endTime", gt=0, allow_inf_nan=False)
    write_control: WriteControl = Field(
        default=WriteControl.TIME_STEP, alias="writeControl"
    )
    write_interval: float = Field(
        alias="writeInterval", gt=0, allow_inf_nan=False
    )
    adjust_time_step: bool = Field(default=False, alias="adjustTimeStep")
    max_co: float | None = Field(
        default=None, gt=0, allow_inf_nan=False, alias="maxCo"
    )
    output: OutputConfig
    precision: PrecisionType

    @model_validator(mode="after")
    def _require_time_step(self) -> ControlConfig:
        if self.adjust_time_step and self.max_co is None:
            raise ValueError("adjustTimeStep requires maxCo")
        if (
            self.write_control is WriteControl.TIME_STEP
            and not self.write_interval.is_integer()
        ):
            raise ValueError("timeStep writeInterval must be an integer")
        return self

    @property
    def n_steps(self) -> int:
        """``endTime / deltaT``, truncated toward zero."""
        return int(self.end_time / self.delta_t)
