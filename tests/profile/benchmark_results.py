"""Rows of the cells-versus-time CSV built from benchmark results."""

from __future__ import annotations

import csv
import json
import statistics
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from tests.profile.case import TIMING_SCOPE, Resolution, resolution_label

FIELDS = [
    "solver",
    "device",
    "resolution",
    "n_cells",
    "n_steps",
    "mean_s",
    "median_s",
    "stddev_s",
    "min_s",
    "max_s",
    "rounds",
    "time_per_step_s",
    "solve_s",
    "solve_per_step_s",
    "cpu_threads",
    "device_name",
    "torch_version",
    "config_id",
    "timing_scope",
    "solve_median_per_step_s",
    "solve_stddev_s",
    "process_peak_rss_bytes",
    "cuda_peak_allocated_bytes",
]

type Row = dict[str, object]


def _solve_columns(
    samples: Sequence[float], n_steps: int, mean: float | None = None
) -> Row:
    """Keep older mean-only results out of the median series."""
    if samples:
        mean = statistics.fmean(samples)
    return {
        "solve_s": mean if mean is not None else "",
        "solve_per_step_s": mean / n_steps if mean is not None else "",
        "solve_median_per_step_s": statistics.median(samples) / n_steps
        if samples
        else "",
        "solve_stddev_s": statistics.pstdev(samples) if samples else "",
    }


def benchmark_row(path: Path) -> Row:
    """Summarize a pytest-benchmark JSON file as one CSV row.

    Parameters
    ----------
    path : Path
        Output of ``--benchmark-json`` holding one motorBike benchmark.

    Returns
    -------
    dict
        Values keyed by :data:`FIELDS`.

    Raises
    ------
    ValueError
        The file does not contain exactly one benchmark.
    """
    benchmarks = json.loads(Path(path).read_text())["benchmarks"]
    if len(benchmarks) != 1:
        raise ValueError(f"expected one benchmark in {path}")
    stats = benchmarks[0]["stats"]
    info = benchmarks[0]["extra_info"]
    n_steps = int(info["n_steps"])
    return {
        "solver": info.get("backend", "gridfoam"),
        "device": info["device"],
        "resolution": resolution_label(tuple(info["resolution"])),
        "n_cells": int(info["n_cells"]),
        "n_steps": n_steps,
        "mean_s": stats["mean"],
        "median_s": stats["median"],
        "stddev_s": stats["stddev"],
        "min_s": stats["min"],
        "max_s": stats["max"],
        "rounds": stats["rounds"],
        "time_per_step_s": stats["mean"] / max(n_steps, 1),
        **_solve_columns(
            info.get("solve_times_s", []), n_steps, info.get("solve_s")
        ),
        "process_peak_rss_bytes": info.get("process_peak_rss_bytes"),
        "cuda_peak_allocated_bytes": info.get("cuda_peak_allocated_bytes"),
        "cpu_threads": info.get("cpu_threads", ""),
        "device_name": info.get("device_name", ""),
        "torch_version": info.get("torch_version", ""),
        "config_id": info.get("config_id", ""),
        "timing_scope": info.get("timing_scope", TIMING_SCOPE),
    }


def timing_row(
    times: Sequence[float],
    *,
    solver: str,
    device: str,
    resolution: Resolution,
    n_cells: int,
    n_steps: int,
    cpu_threads: int | str = "",
    device_name: str = "",
    torch_version: str = "",
    config_id: str = "",
    solve_times: Sequence[float] = (),
) -> Row:
    """Summarize raw wall times as one CSV row.

    Parameters
    ----------
    times : sequence of float
        Wall time of each round in seconds.
    solver : str
        ``"gridfoam"`` or ``"openfoam"``.
    device : str
        Device that ran the case.
    resolution : tuple of int
        Root resolution.
    n_cells : int
        Cells of the mesh.
    n_steps : int
        Steps of each round.
    cpu_threads : int or str, optional
        CPU threads, or empty when unknown.
    device_name : str, optional
        Device description.
    torch_version : str, optional
        Torch version, empty for OpenFOAM.
    config_id : str, optional
        Identifier of the gridfoam case.
    solve_times : sequence of float, optional
        Solver-only time of each round; ``solve_s`` is their mean and
        stays empty when none are given.

    Returns
    -------
    dict
        Values keyed by :data:`FIELDS`.

    Raises
    ------
    ValueError
        ``times`` is empty.
    """
    if not times:
        raise ValueError("at least one round is required")
    mean = statistics.fmean(times)
    return {
        "solver": solver,
        "device": device,
        "resolution": resolution_label(resolution),
        "n_cells": n_cells,
        "n_steps": n_steps,
        "mean_s": mean,
        "median_s": statistics.median(times),
        "stddev_s": statistics.stdev(times) if len(times) > 1 else 0.0,
        "min_s": min(times),
        "max_s": max(times),
        "rounds": len(times),
        "time_per_step_s": mean / max(n_steps, 1),
        **_solve_columns(solve_times, n_steps),
        "process_peak_rss_bytes": None,
        "cuda_peak_allocated_bytes": None,
        "cpu_threads": cpu_threads,
        "device_name": device_name,
        "torch_version": torch_version,
        "config_id": config_id,
        "timing_scope": "Allrun / rank-0 ExecutionTime"
        if solver == "openfoam"
        else TIMING_SCOPE,
    }


def write_rows(csv_path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    """Write rows with the :data:`FIELDS` header, replacing the file.

    Parameters
    ----------
    csv_path : Path
        Destination CSV; parent directories are created.
    rows : iterable of mapping
        Values keyed by :data:`FIELDS`; missing keys are left empty.
    """
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in FIELDS})


def read_rows(csv_path: Path) -> list[dict[str, str]]:
    """Read rows written by :func:`write_rows`.

    Parameters
    ----------
    csv_path : Path
        CSV with the :data:`FIELDS` header.

    Returns
    -------
    list of dict
        Rows as strings keyed by column name.
    """
    with Path(csv_path).open(newline="") as stream:
        return list(csv.DictReader(stream))
