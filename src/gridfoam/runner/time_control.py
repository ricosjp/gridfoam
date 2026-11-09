"""Time advancement and field-output schedules for a configured case."""

from __future__ import annotations

import math
from dataclasses import dataclass

from gridfoam.algorithm.support.courant import courant_number, next_delta_t
from gridfoam.core.fields import FaceField
from gridfoam.meta.config.control import ControlConfig
from gridfoam.meta.enums import WriteControl


def validate_time_control(control: ControlConfig, *, steady: bool) -> None:
    """Reject ambiguous schedules before constructing a mesh or output.

    Parameters
    ----------
    control : ControlConfig
        End time, step width and write schedule to check.
    steady : bool
        Whether the case advances by SIMPLE iteration counts.

    Raises
    ------
    ValueError
        A time or write setting is nonpositive, nonfinite, or
        incompatible with ``steady``.
    """
    for name, value in (
        ("endTime", control.end_time),
        ("deltaT", control.delta_t),
        ("writeInterval", control.write_interval),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if control.write_control not in (
        WriteControl.TIME_STEP,
        WriteControl.RUN_TIME,
        WriteControl.ADJUSTABLE_RUN_TIME,
    ):
        raise ValueError(
            f"writeControl={control.write_control} is not supported"
        )
    if (
        control.write_control is WriteControl.TIME_STEP
        and not control.write_interval.is_integer()
    ):
        raise ValueError("timeStep writeInterval must be an integer")
    if steady and control.adjust_time_step:
        raise ValueError(
            "SIMPLE uses iteration counts and cannot adjust deltaT"
        )
    if (
        steady
        and control.write_control is not WriteControl.TIME_STEP
        and not control.write_interval.is_integer()
    ):
        raise ValueError(
            "SIMPLE writeInterval must be an integer iteration count"
        )
    if control.max_co is not None and not math.isfinite(control.max_co):
        raise ValueError("maxCo must be finite")


@dataclass
class TimeControl:
    """Advance to ``endTime`` and include a shortened final time step.

    Attributes
    ----------
    config : ControlConfig
        ``controlDict`` settings.
    index : int
        Number of steps started so far.
    time : float
        Time at the end of the current step.
    delta_t : float or None
        Width of the current step.
    next_write : float
        Next scheduled write time for run-time write control.
    """

    config: ControlConfig
    index: int = 0
    time: float = 0.0
    delta_t: float | None = None
    next_write: float = 0.0

    def __post_init__(self) -> None:
        self.delta_t = self.config.delta_t
        self.next_write = self.config.write_interval

    @property
    def tolerance(self) -> float:
        """Tolerance for comparing the current time with the run end time."""
        return 1e-12 * max(abs(self.config.end_time), abs(self.time))

    @property
    def finished(self) -> bool:
        """Whether the current time has reached the configured end time."""
        return self.time >= self.config.end_time - self.tolerance

    def advance(self, phi: FaceField | None) -> tuple[float, float]:
        """Return this and the previous step widths for time-history terms.

        Parameters
        ----------
        phi : FaceField or None
            Flux used to adjust the step from the Courant number.

        Returns
        -------
        dt : float
            Width of the step just started.
        previous : float
            Previous step width, equal to ``dt`` on the first step.

        Raises
        ------
        ValueError
            Adjustable stepping lacks a flux or ``maxCo``, or the step
            cannot advance the simulation time.
        """
        assert self.delta_t is not None
        previous = self.delta_t
        dt = self.config.delta_t
        if self.config.adjust_time_step:
            dt = previous
            if phi is None or self.config.max_co is None:
                raise ValueError(
                    "adjustTimeStep requires a flow flux and maxCo"
                )
            dt = next_delta_t(
                dt, courant_number(phi, dt).maximum, self.config.max_co
            )
        dt = min(dt, self.config.end_time - self.time)
        if self.config.write_control is WriteControl.ADJUSTABLE_RUN_TIME:
            dt = min(dt, self.next_write - self.time)
        if not math.isfinite(dt) or dt <= 0 or self.time + dt == self.time:
            raise ValueError("time step cannot advance simulation time")
        self.time += dt
        self.index += 1
        self.delta_t = dt
        return dt, dt if self.index == 1 else previous

    def should_write(self, *, converged: bool) -> bool:
        """Write scheduled samples and the final state on termination.

        Parameters
        ----------
        converged : bool
            Whether the run is stopping because residuals are met.

        Returns
        -------
        bool
            True when a sample or the final state should be written.
        """
        if self.config.write_control is WriteControl.TIME_STEP:
            due = self.index % int(self.config.write_interval) == 0
        else:
            due = self.time >= self.next_write - self.tolerance
            if due:
                interval = self.config.write_interval
                self.next_write = (
                    math.floor((self.time + self.tolerance) / interval) + 1
                ) * interval
        return due or self.finished or converged
