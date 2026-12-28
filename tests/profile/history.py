"""Local motorBike benchmark records shared by the CLI and documentation."""

from __future__ import annotations

import json
import platform
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "tests/profile/outputs/benchmark"
PUBLISHED = ROOT / "docs/benchmarks"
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
