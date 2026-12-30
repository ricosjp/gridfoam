"""Collect solver results and assess drag consistently for both solvers."""

import csv
import math
import re
from dataclasses import astuple, dataclass, field
from pathlib import Path

import numpy as np

RESIDUAL = 1e-8
WINDOW = 100
CD_SPREAD = 0.001
PERIODS = 5
DURATION = 40.0
SOLVER_FIELDS = ("Ux", "Uy", "Uz", "p")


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


_TIME = re.compile(r"^Time\s*=\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)$")
_SOLVE = re.compile(
    r"^(\w+):\s+Solving for (Ux|Uy|Uz|U|p),"
    r"\s+Initial residual = ([^,]+),\s+Final residual = ([^,]+),"
    r"\s+No Iterations (\d+)$"
)
_CONTINUITY = re.compile(
    r"^time step continuity errors\s*:\s*sum local = ([^,]+),"
    r"\s*global = ([^,]+),\s*cumulative = (\S+)$"
)
# OpenFOAM writes labelled force components or a table. Ignore Cd(f)/Cd(r).
_FORCE = re.compile(
    r"^(Cd|Cl)\s*:\s*(\S+)\s+(?:\(pressure:\s*)?(\S+)\s+(?:viscous:\s*)?([^\s)]+)"
)


@dataclass
class _Solve:
    solver: str
    initial: float
    final: float
    iters: int


@dataclass
class _OpenFOAMStep:
    time: float
    solves: dict[str, _Solve] = field(default_factory=dict)
    drag: tuple[float, float, float] | None = None
    lift: float | None = None
    continuity: tuple[float, float, float] | None = None

    def read_line(self, line: str) -> None:
        if match := _SOLVE.match(line):
            solver, name, initial, final, iters = match.groups()
            if name == "U":
                name = "Ux"
            # Retain the first initial and last final residual across
            # correctors, and sum the linear iterations for diagnostics.
            if name in self.solves:
                self.solves[name].final = float(final)
                self.solves[name].iters += int(iters)
            else:
                self.solves[name] = _Solve(
                    solver.lower(), float(initial), float(final), int(iters)
                )
        elif match := _CONTINUITY.match(line):
            local, total, cumulative = match.groups()
            self.continuity = float(local), float(total), float(cumulative)
        elif match := _FORCE.match(line):
            name, total, pressure, viscous = match.groups()
            if name == "Cd":
                self.drag = float(total), float(pressure), float(viscous)
            else:
                self.lift = float(total)

    def sample(self) -> Sample:
        if self.drag is None or self.lift is None:
            raise ValueError(f"Missing force components at {self.time}")
        if missing := set(SOLVER_FIELDS).difference(self.solves):
            raise ValueError(f"Missing residuals for {missing} at {self.time}")
        u = max(self.solves[name].initial for name in SOLVER_FIELDS[:3])
        return Sample(
            self.time, *self.drag, self.lift, u, self.solves["p"].initial
        )

    def solver_row(self) -> list[object]:
        row: list[object] = [self.time]
        for name in SOLVER_FIELDS:
            solve = self.solves.get(name)
            row.extend([*astuple(solve), 1] if solve else [""] * 5)
        return row


def _openfoam_steps(log: Path) -> list[_OpenFOAMStep]:
    """Read SIMPLE iterations or PIMPLE steps in one pass."""
    steps = []
    with log.open() as stream:
        for raw in stream:
            line = raw.strip()
            if match := _TIME.match(line):
                steps.append(_OpenFOAMStep(float(match[1])))
            elif steps:
                steps[-1].read_line(line)
    return [s for s in steps if s.solves or s.continuity is not None]


def collect_openfoam(log: Path) -> list[Sample]:
    """Collect the force history and write the two gridfoam-format CSVs."""
    steps = _openfoam_steps(log)
    history = [step.sample() for step in steps]
    _write_openfoam_diagnostics(log.parent, steps)
    return history


def _has_solver_info(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open(newline="") as stream:
        return "Ux_initial" in next(csv.reader(stream), [])


def _write_openfoam_diagnostics(
    folder: Path, steps: list[_OpenFOAMStep]
) -> None:
    info = folder / "solver_info.csv"
    continuity = folder / "continuity_error.csv"
    if not _has_solver_info(info) and any(s.solves for s in steps):
        columns = ("solver", "initial", "final", "iters", "converged")
        header = [f"{n}_{c}" for n in SOLVER_FIELDS for c in columns]
        with info.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["time", *header])
            writer.writerows(s.solver_row() for s in steps if s.solves)
    if not continuity.exists() and any(s.continuity is not None for s in steps):
        with continuity.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["time", "local", "global", "cumulative"])
            for step in steps:
                if step.continuity is not None:
                    writer.writerow([step.time, *step.continuity])


def ensure_diagnostics(folder: Path, solver: str) -> bool:
    """Use saved CSVs from either solver, recovering older OpenFOAM runs."""
    info = folder / "solver_info.csv"
    continuity = folder / "continuity_error.csv"
    if _has_solver_info(info) and continuity.is_file():
        return True
    if solver == "openfoam":
        for name in ("log.pimpleFoam", "log.simpleFoam"):
            log = folder / name
            if log.is_file():
                _write_openfoam_diagnostics(folder, _openfoam_steps(log))
                return _has_solver_info(info) and continuity.is_file()
    return False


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
