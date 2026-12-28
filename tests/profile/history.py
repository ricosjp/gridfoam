"""Local motorBike benchmark records shared by the CLI and documentation."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(
    os.environ.get(
        "GRIDFOAM_BENCHMARK_DIR", ROOT / "tests/profile/outputs/benchmark"
    )
)
PUBLISHED = ROOT / "docs/benchmarks"
DATA_SCRIPT = Path("_static/performance-data.js")
type Run = dict[str, Any]


def _git(*args: str) -> str:
    """Read metadata when running in a checkout or an unpacked source tree."""
    try:
        result = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return ""
    return result.stdout.strip()


def _cpu_name() -> str:
    """Prefer a processor model over a generic architecture name."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def start_run(root: Path) -> tuple[Path, Run]:
    """Allocate a unique directory for each sweep, including concurrent runs."""
    now = datetime.now(UTC)
    commit = _git("rev-parse", "HEAD")
    revision = commit[:10] or "unversioned"
    run_id = f"{now:%Y%m%dT%H%M%SZ}-{revision}-{uuid.uuid4().hex[:8]}"
    dirty = bool(_git("status", "--porcelain")) if commit else None
    path = root / run_id
    path.mkdir(parents=True)
    return path, {
        "run_id": run_id,
        "started_at": now.isoformat(),
        "commit": commit,
        "dirty": dirty,
        "cpu": _cpu_name(),
        "platform": platform.system(),
        "python": platform.python_version(),
        "warmups": 1,
    }


def save_run(path: Path, run: Run) -> None:
    """Make the summary visible to readers only once it is complete."""
    pending = path / "summary.tmp"
    pending.write_text(json.dumps(run, indent=2, allow_nan=False) + "\n")
    pending.replace(path / "summary.json")


def load_runs(local: Path | None, shared: Path = PUBLISHED) -> list[Run]:
    """Merge local and exported summaries once per run, oldest first."""
    runs = {}
    local_paths = local.glob("*/summary.json") if local else ()
    for path in (*local_paths, *shared.glob("*.json")):
        run = json.loads(path.read_text())
        runs[run["run_id"]] = run
    return sorted(runs.values(), key=lambda r: (r["started_at"], r["run_id"]))


def export_run(run_id: str, local: Path, shared: Path) -> Path:
    """Copy one complete summary to the docs without pytest machine metadata."""
    if not run_id or Path(run_id).name != run_id or run_id == "..":
        raise ValueError("Specify a run ID from the benchmark output")
    source = local / run_id / "summary.json"
    data = source.read_text()
    run = json.loads(data)
    if run["run_id"] != run_id or run["failed"] or not run["results"]:
        raise ValueError(f"Cannot export incomplete or mismatched run {run_id}")
    shared.mkdir(parents=True, exist_ok=True)
    target = shared / f"{run_id}.json"
    if target.exists() and target.read_text() != data:
        raise FileExistsError(f"Different summary already exported to {target}")
    target.write_text(data)
    return target


def series_key(run: Run, point: Run) -> tuple[object, ...]:
    """Match timings only across equivalent workloads and machines."""
    version = (
        run.get("openfoam_version")
        if point["solver"] == "openfoam"
        else point["torch_version"]
    )
    return (
        run["cpu"],
        run["platform"],
        run["python"],
        run["warmups"],
        version,
        point["solver"],
        point["device"],
        point["device_name"],
        point["cpu_threads"],
        point["config_id"],
        point["resolution"],
        point["n_steps"],
        point["n_cells"],
        point["rounds"],
        point["timing_scope"],
    )


def comparisons(current: Run, runs: list[Run]) -> list[tuple[str, str, float]]:
    """Report percent change against the latest matching complete run."""
    if current["failed"]:
        return []
    previous = {}
    for run in runs:
        if run["failed"] or run["started_at"] >= current["started_at"]:
            continue
        for point in run["results"]:
            previous[series_key(run, point)] = (
                run["run_id"],
                point["solve_median_per_step_s"],
            )
    changes = []
    for point in current["results"]:
        match = previous.get(series_key(current, point))
        if match and match[1] > 0:
            label = f"{point['solver']} {point['device']} {point['resolution']}"
            delta = point["solve_median_per_step_s"] / match[1] - 1
            changes.append((label, match[0], 100 * delta))
    return changes


def write_data(path: Path, runs: list[Run]) -> None:
    """Group comparable results in a script that also works with file URLs."""
    series = {}
    for run in runs:
        for point in run["results"]:
            key = series_key(run, point)
            point["series"] = series.setdefault(key, len(series))
    data = json.dumps(runs, allow_nan=False)
    path.write_text(f"window.gridfoamRuns = {data};\n")


def report_run(root: Path, run: Run) -> None:
    """Compare the new run and refresh an existing local documentation build."""
    runs = load_runs(root)
    for label, prior, delta in comparisons(run, runs):
        warning = " (possible slowdown)" if delta > 20 else ""
        print(f"{label}: median solve/step {delta:+.1f}% vs {prior}{warning}")
    script = ROOT / "docs/build" / DATA_SCRIPT
    if (
        not os.environ.get("CI")
        and root.resolve() == RUNS.resolve()
        and script.is_file()
    ):
        write_data(script, runs)
        print(f"Updated {script}")


def main() -> None:
    """Export the selected summary for inclusion in a documentation commit."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("run_id")
    args = parser.parse_args()
    try:
        print(export_run(args.run_id, RUNS, PUBLISHED))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
