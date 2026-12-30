"""Run matched drag experiments from the repository root."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import re
import subprocess
from dataclasses import asdict, astuple, fields, replace
from functools import partial
from pathlib import Path

import torch

from gridfoam.meta.field_names import VELOCITY
from gridfoam.runner import Runner, Simulation, StepResult

from .cases import (
    DEFAULT_MESH,
    MESHES,
    OUTPUTS,
    SOLVERS,
    Trial,
    gridfoam_config,
    parameters,
    render_openfoam,
)
from .results import RESIDUAL, WINDOW, Result, Sample, assess, collect_openfoam


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = parameters()
    names = [c.name for c in defaults.case]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--solver",
        choices=(*SOLVERS, "all"),
        default="all",
        help="Default: both gridfoam and OpenFOAM.",
    )
    parser.add_argument(
        "--mesh",
        choices=MESHES,
        nargs="+",
        default=[DEFAULT_MESH],
        help="Surface resolution. Default: medium (D/16).",
    )
    parser.add_argument("--cases", choices=names, nargs="+", default=names)
    parser.add_argument("--re", type=float, nargs="+", default=defaults.Re)
    parser.add_argument(
        "--steps",
        type=int,
        help="Limit steady iterations or transient time steps.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=OUTPUTS)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show conditions without running a solver.",
    )
    args = parser.parse_args(argv)
    if any(not math.isfinite(v) or v <= 0 for v in args.re):
        parser.error("Re must be positive and finite")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    return args


def plan(args: argparse.Namespace) -> list[tuple[Trial, str]]:
    config = parameters()
    levels = dict.fromkeys(args.mesh)
    reynolds = dict.fromkeys(args.re)
    solvers = SOLVERS if args.solver == "all" else (args.solver,)
    return [
        (Trial(case, value, mesh, args.steps), solver)
        for case in config.case
        if case.name in args.cases
        for value in reynolds
        for mesh in levels
        for solver in solvers
    ]


def _seed(case: Simulation, index: int, time: float, *, speed: float) -> None:
    """Apply the OpenFOAM setFields cross-flow perturbation once."""
    if index != 1:
        return
    velocity = case.fields[VELOCITY]
    x, y, _ = case.mesh.grid.cell_centers.T
    wake = (x >= 1) & (x <= 2) & (y.abs() <= 0.5)
    data = velocity.data.clone()
    data[wake, 1] = 0.2 * speed
    case.state = case.state.with_fields(
        {VELOCITY: velocity.with_data(data)}
    ).with_initial_flow(case.pressure_name)


def _sample(step: StepResult, scale: float) -> Sample:
    force = step.forces
    if force is None:
        raise ValueError("Missing force sample")

    def initial(field: str) -> float:
        return next(
            r.performance.initial_residual
            for r in step.records
            if r.name == field
        )

    return Sample(
        step.time,
        float(force.coefficients.Cd),
        float(force.loads.pressure_force[0]) / scale,
        float(force.loads.viscous_force[0]) / scale,
        float(force.coefficients.Cl),
        initial("U"),
        initial("p"),
    )


def _gridfoam(
    trial: Trial, target: Path, device: str
) -> tuple[list[Sample], int]:
    target.mkdir(parents=True)
    config = gridfoam_config(trial, target, device)
    speed = trial.shape.magU_ref
    scale = 0.5 * speed**2 * trial.shape.A_ref
    before = partial(_seed, speed=speed) if trial.transient else None
    samples = []
    cells = 0
    runner = Runner.from_config(config)
    case = runner.prepare()
    for step in runner.iterate(case, before_step=before):
        cells = step.velocity.data.shape[0]
        samples.append(_sample(step, scale))
        # SIMPLE's built-in stop uses the last pressure correction. Compare
        # first solves instead, as in the OpenFOAM residual history.
        if not trial.transient and step.index < trial.count and _ready(samples):
            runner.writer.write(case, step)
            runner.writer.finish(case)
            break
    return samples, cells


def _ready(samples: list[Sample]) -> bool:
    last = samples[-1]
    if max(last.u, last.p) > RESIDUAL:
        return False
    return assess(samples[-WINDOW - 1 :]).accepted


def _openfoam(trial: Trial, target: Path) -> tuple[list[Sample], int]:
    render_openfoam(trial, target)
    subprocess.run(["sh", "./Allrun"], cwd=target, check=True)
    log = "log.pimpleFoam" if trial.transient else "log.simpleFoam"
    check = (target / "log.checkMesh").read_text()
    cells = re.search(r"^\s*cells:\s+(\d+)", check, re.MULTILINE)
    if not cells:
        raise ValueError("No cell count from checkMesh")
    return collect_openfoam(target / log), int(cells[1])


def _inputs(trial: Trial, solver: str, device: str) -> dict:
    """Identify a simulation independently of the reports that use it."""
    return {
        "shape": trial.shape.name,
        "re": trial.re,
        "mesh": trial.mesh,
        "solver": solver,
        "n_cells_between_levels": (
            trial.shape.n_cells_between_levels if solver == "gridfoam" else None
        ),
        "device": device if solver == "gridfoam" else "cpu",
        "mode": "PIMPLE" if trial.transient else "SIMPLE",
        "context": trial.context(),
        "geometry": hashlib.sha256(
            trial.shape.mesh_path.read_bytes()
        ).hexdigest(),
    }


def _completed(trial: Trial, solver: str, target: Path, device: str) -> bool:
    """Reuse completed runs only when the requested inputs still match."""
    if not target.exists():
        return False
    summary = target / "summary.json"
    history = target / "history.csv"
    if summary.is_file() and history.is_file():
        row = json.loads(summary.read_text())
        if solver == "gridfoam":
            row.setdefault("n_cells_between_levels", 0)
        inputs = _inputs(trial, solver, device)
        if all(row.get(key) == value for key, value in inputs.items()):
            with history.open("rb") as stream:
                # One header followed by one row per recorded solver step.
                if sum(1 for _ in stream) - 1 == row.get("steps"):
                    return True
    raise FileExistsError(
        f"Incomplete or incompatible run at {target}. Use a new --output root."
    )


def _save(
    trial: Trial,
    solver: str,
    target: Path,
    history: list[Sample],
    cells: int,
    result: Result,
    device: str = "cpu",
) -> None:
    with (target / "history.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([field.name for field in fields(Sample)])
        writer.writerows(astuple(s) for s in history)
    row = dict(
        **_inputs(trial, solver, device),
        cells=cells,
        steps=len(history),
        **asdict(result),
    )
    pending = target / "summary.tmp"
    pending.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    pending.replace(target / "summary.json")


def execute(trial: Trial, solver: str, root: Path, device: str) -> Result:
    """A complete summary is the only signal that a run may be plotted."""
    target = trial.directory(root, solver)
    if target.exists():
        raise FileExistsError(
            f"{target} already exists. Use a new --output root."
        )
    if solver == "gridfoam":
        history, cells = _gridfoam(trial, target, device)
    else:
        history, cells = _openfoam(trial, target)
    if trial.transient:
        history = [
            replace(s, t=s.t * trial.shape.magU_ref / trial.shape.L_ref)
            for s in history
        ]
    result = assess(history, transient=trial.transient)
    _save(trial, solver, target, history, cells, result, device)
    return result


def main() -> None:
    args = parse_args()
    for trial, solver in plan(args):
        target = trial.directory(args.output, solver)
        if _completed(trial, solver, target, args.device):
            print(f"Reusing {target}", flush=True)
            continue
        mode = "PIMPLE" if trial.transient else "SIMPLE"
        spacing = (
            f"  n_cells_between_levels={trial.shape.n_cells_between_levels}"
            if solver == "gridfoam"
            else ""
        )
        print(
            f"{target}  {mode}  nu={trial.nu:g}  steps={trial.count}{spacing}",
            flush=True,
        )
        if args.dry_run:
            continue
        result = execute(trial, solver, args.output, args.device)
        print(result, flush=True)
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
