"""Use one definition of a reportable force for both CFD solvers."""

import math
from dataclasses import astuple, dataclass

import numpy as np

RESIDUAL = 1e-8
WINDOW = 100
CD_SPREAD = 0.001
PERIODS = 5
DURATION = 40.0


@dataclass(frozen=True)
class Sample:
    """Iteration or tU/D, forces and first U and p residuals."""

    t: float
    cd: float
    pressure: float
    viscous: float
    lift: float
    u: float
    p: float


@dataclass(frozen=True)
class Result:
    """Rejected runs retain diagnostic histories but have no comparable Cd."""

    status: str
    cd: float | None = None
    pressure: float | None = None
    viscous: float | None = None
    cycles: int = 0
    st: float | None = None

    @property
    def accepted(self) -> bool:
        return self.cd is not None


def reference(shape: str, re: float) -> float | None:
    """Clift, Grace & Weber (1978) and Sucker & Brauer (1975)."""
    if shape == "cylinder":
        return (
            6.8 / re**0.89
            + 1.96 / math.sqrt(re)
            + 1.18
            - 0.0004 * re / (1 + 3.63e-7 * re**2)
        )
    if shape != "sphere" or re > 260:
        return None
    if re < 0.01:
        correction = 3 * re / 16
    elif re < 20:
        correction = 0.1315 * re ** (0.82 - 0.05 * math.log10(re))
    else:
        correction = 0.1935 * re**0.6305
    return 24 / re * (1 + correction)


def assess(history: list[Sample], *, transient: bool = False) -> Result:
    """Check stability before reporting steady or periodic drag."""
    values = _validated(history)
    t, cd, pressure, viscous, lift, u, p = values.T
    if transient:
        return _periodic(t, values[:, 1:4], lift)
    if len(history) <= WINDOW:
        return Result("short history")
    if max(u[-1], p[-1]) > RESIDUAL:
        return Result("high residual")
    final = history[-1]
    spread = np.ptp(cd[-(WINDOW + 1) :])
    if final.cd <= 0 or spread > CD_SPREAD * final.cd:
        return Result("drifting Cd")
    return Result("converged", final.cd, final.pressure, final.viscous)


def _validated(history: list[Sample]) -> np.ndarray:
    if not history:
        raise ValueError("Empty force history")
    values = np.array([astuple(sample) for sample in history], dtype=float)
    t, cd, pressure, viscous, lift, u, p = values.T
    if not np.isfinite(values).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Expected finite samples at increasing times")
    intervals = np.diff(t)
    if intervals.size and not np.allclose(intervals, intervals[0], rtol=1e-4):
        raise ValueError("Irregular sample spacing")
    if not np.allclose(cd, pressure + viscous, atol=1e-8, rtol=2e-6):
        raise ValueError("Pressure and viscous contributions do not sum to Cd")
    return values


def _crossings(t: np.ndarray, lift: np.ndarray) -> np.ndarray:
    """Interpolate positive-going crossings of the window mean."""
    y = lift - lift.mean()
    idx = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
    return t[idx] - y[idx] * np.diff(t)[idx] / np.diff(y)[idx]


def _periodic(t: np.ndarray, drag: np.ndarray, lift: np.ndarray) -> Result:
    if t[-1] < 2 * DURATION:
        return Result("short history")
    keep = t >= t[-1] - DURATION
    crossings = _crossings(t[keep], lift[keep])
    cycles = max(0, len(crossings) - 1)
    if cycles < PERIODS:
        return Result("too few cycles", cycles=cycles)
    lengths = np.diff(crossings)
    # Integrate between interpolated crossings, excluding both partial cycles.
    edges = [np.interp(crossings, t, column) for column in drag.T]
    areas = []
    amplitudes = []
    for i, (a, b) in enumerate(zip(crossings[:-1], crossings[1:], strict=True)):
        inner = (t > a) & (t < b)
        amplitudes.append(np.ptp(lift[(t >= a) & (t <= b)]))
        points = np.vstack(
            (np.array(edges)[:, i], drag[inner], np.array(edges)[:, i + 1])
        )
        areas.append(np.trapezoid(points, np.r_[a, t[inner], b], axis=0))
    means = np.asarray(areas)[:, 0] / lengths
    if not _settled(lengths, np.asarray(amplitudes), means):
        return Result("unsettled cycles", cycles=cycles)
    cd, pressure, viscous = np.sum(areas, axis=0) / lengths.sum()
    return Result(
        "periodic",
        float(cd),
        float(pressure),
        float(viscous),
        cycles,
        float(1 / lengths.mean()),
    )


def _settled(
    lengths: np.ndarray, amplitudes: np.ndarray, means: np.ndarray
) -> bool:
    return bool(
        amplitudes.min() > 0.01
        and np.ptp(amplitudes) <= 0.1 * amplitudes.mean()
        and np.ptp(lengths) <= 0.05 * lengths.mean()
        and np.ptp(means) <= 0.01 * means.mean()
    )
