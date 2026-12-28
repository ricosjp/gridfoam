"""Time advancement and field-output schedules for a configured case."""

from __future__ import annotations

import math
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

from gridfoam.algorithm.support.courant import courant_number, next_delta_t
from gridfoam.core.fields import FaceField
from gridfoam.meta.config.control import ControlConfig
from gridfoam.meta.enums import WriteControl


@contextmanager
def step_context(
    index: int, time: float | None = None, dt: float | None = None
) -> Generator[None, None, None]:
    """Annotate a failed step with its index and available clock values."""
    try:
        yield
    except Exception as exc:
        note = f"at step {index}"
        if time is not None and dt is not None:
            note += f", time {time:g}, deltaT {dt:g}"
        exc.add_note(note)
        raise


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
    sample_due : bool
        Whether the current step reached a scheduled write.
    """

    config: ControlConfig
    index: int = 0
    time: float = 0.0
    delta_t: float | None = None
    next_write: float = 0.0
    sample_due: bool = False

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
        """Advance the clock and return the current and previous step widths.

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
        self.sample_due = self._reach_write_schedule()
        return dt, dt if self.index == 1 else previous

    def should_write(self, *, converged: bool) -> bool:
        """Return whether this step writes a sample or the final state.

        Parameters
        ----------
        converged : bool
            Whether the run is stopping because residuals are met.

        Returns
        -------
        bool
            True when a sample is scheduled, the end time is reached or the
            run has converged.
        """
        return self.sample_due or self.finished or converged

    def _reach_write_schedule(self) -> bool:
        """Report a scheduled write and move run-time writes to the next."""
        if self.config.write_control is WriteControl.TIME_STEP:
            return self.index % int(self.config.write_interval) == 0
        if self.time < self.next_write - self.tolerance:
            return False
        interval = self.config.write_interval
        self.next_write = (
            math.floor((self.time + self.tolerance) / interval) + 1
        ) * interval
        return True
