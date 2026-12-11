"""Sweep motorBike resolutions for gridfoam CPU/CUDA and OpenFOAM.

Each gridfoam point runs in a fresh pytest-benchmark process. OpenFOAM
runs in this process on a temporary copy of its example case. Results go
to ``cells_vs_time.csv``, ``cells_vs_time.png`` and ``summary.json``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from tests.profile.benchmark_openfoam import (
    OpenFoamCase,
    openfoam_device_name,
    openfoam_n_procs,
)
from tests.profile.benchmark_results import (
    Row,
    benchmark_row,
    timing_row,
    write_rows,
)
from tests.profile.case import (
    PROFILE_DIR,
    REPO_DIR,
    Resolution,
    add_case_arguments,
    available_devices,
    case_arguments,
    config_id,
    load_case,
    positive_int,
    resolution_label,
)
from tests.profile.plot_cells_vs_time import plot_cells_vs_time

DEFAULT_RESOLUTIONS: list[Resolution] = [
    (5, 2, 2),
    (10, 4, 4),
    (20, 8, 8),
    (40, 16, 16),
]
DEFAULT_OUTPUT = PROFILE_DIR / "outputs" / "benchmark"
TARGET = "tests/profile/test_motorBike.py::test_benchmark_motorbike"
MARKERS = {"cpu": "benchmark and not gpu", "cuda": "benchmark and gpu"}


def pytest_command(
    args: argparse.Namespace,
    device: str,
    resolution: Resolution,
    json_path: Path,
) -> list[str]:
    """Command that benchmarks one gridfoam point in a fresh process.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line options.
    device : str
        ``"cpu"`` or ``"cuda"``.
    resolution : tuple of int
        Root resolution.
    json_path : Path
        Destination of ``--benchmark-json``.

    Returns
    -------
    list of str
        ``python -m pytest`` command.
    """
    return [
        sys.executable,
        "-m",
        "pytest",
        TARGET,
        "-o",
        "addopts=",
        "--import-mode=importlib",
        "-m",
        MARKERS[device],
        "-q",
        "--backend",
        "gridfoam",
        "--device",
        device,
        "--resolution",
        ",".join(map(str, resolution)),
        "--rounds",
        str(args.rounds),
        f"--benchmark-json={json_path}",
        *case_arguments(args),
    ]


def run_gridfoam(
    args: argparse.Namespace,
    device: str,
    resolution: Resolution,
    output: Path,
) -> Row:
    """Benchmark one gridfoam point and read its CSV row.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line options.
    device : str
        ``"cpu"`` or ``"cuda"``.
    resolution : tuple of int
        Root resolution.
    output : Path
        Directory for the pytest-benchmark JSON.

    Returns
    -------
    dict
        CSV row of the benchmark.

    Raises
    ------
    subprocess.CalledProcessError
        The pytest process failed.
    """
    json_path = (
        output / f"gridfoam-{device}-{resolution_label(resolution)}.json"
    )
    json_path.unlink(missing_ok=True)
    command = pytest_command(args, device, resolution, json_path)
    subprocess.run(command, cwd=REPO_DIR, check=True)
    return benchmark_row(json_path)


def run_openfoam(
    args: argparse.Namespace, resolution: Resolution, output: Path
) -> Row:
    """Run OpenFOAM ``--rounds`` times on a temporary copy.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line options.
    resolution : tuple of int
        Root resolution used for ``blockMeshDict``.
    output : Path
        Directory for the per-resolution JSON.

    Returns
    -------
    dict
        CSV row of the runs.
    """
    config = load_case(
        args.case_config, "cpu", resolution, args.steps, args.end_time
    )
    control = config.simulator.control
    case = OpenFoamCase(
        resolution, end_time=control.end_time, serial=args.openfoam_serial
    )
    results = [case.run() for _ in range(args.rounds)]
    n_procs = case.n_procs
    row = timing_row(
        [result.elapsed_s for result in results],
        solver="openfoam",
        device="cpu",
        resolution=resolution,
        n_cells=results[-1].n_cells,
        n_steps=control.n_steps,
        cpu_threads=n_procs,
        device_name=openfoam_device_name(n_procs),
        config_id=config_id(config),
        solve_times=[result.solve_s for result in results],
    )
    path = output / f"openfoam-cpu-{resolution_label(resolution)}.json"
    path.write_text(
        json.dumps(
            {
                "row": row,
                "times_s": [result.elapsed_s for result in results],
                "solve_times_s": [result.solve_s for result in results],
            },
            indent=2,
        )
    )
    return row


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the sweep options.

    Parameters
    ----------
    argv : list of str, optional
        Arguments, or ``sys.argv[1:]`` when omitted.

    Returns
    -------
    argparse.Namespace
        Parsed options with default resolutions filled in. Without
        ``--cpu-threads``, gridfoam uses as many torch threads as
        OpenFOAM uses processes: one with ``--openfoam-serial``, else the
        MPI ranks of the example.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target",
        nargs="?",
        choices=["all", "openfoam"],
        default="all",
        help="'openfoam' runs only the OpenFOAM sweep and requires it",
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        choices=["cpu", "cuda"],
        default=["cpu", "cuda"],
    )
    parser.add_argument(
        "--without-openfoam",
        action="store_true",
        help="skip the OpenFOAM sweep",
    )
    parser.add_argument(
        "--openfoam-only",
        action="store_true",
        help="same as the 'openfoam' target",
    )
    parser.add_argument(
        "--openfoam-serial",
        action="store_true",
        help="run OpenFOAM in one process (Allrun -serial)",
    )
    parser.add_argument("--rounds", type=positive_int, default=1)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    add_case_arguments(parser, multiple_resolutions=True)
    args = parser.parse_args(argv)
    if args.openfoam_only:
        args.target = "openfoam"
    if args.target == "openfoam" and args.without_openfoam:
        parser.error("the openfoam target conflicts with --without-openfoam")
    args.resolution = args.resolution or list(DEFAULT_RESOLUTIONS)
    if args.cpu_threads is None:
        # Give gridfoam on CPU as many cores as OpenFOAM uses processes.
        args.cpu_threads = 1 if args.openfoam_serial else openfoam_n_procs()
    return args


def main(argv: list[str] | None = None) -> int:
    """Run the sweep and write the CSV, plot and summary.

    Parameters
    ----------
    argv : list of str, optional
        Arguments, or ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        Zero when every requested point succeeded.
    """
    args = parse_args(argv)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    openfoam_only = args.target == "openfoam"
    devices = [] if openfoam_only else available_devices(args.devices)

    run_of = not args.without_openfoam
    skipped: list[str] = []
    if run_of and not OpenFoamCase.available():
        if openfoam_only:
            raise RuntimeError(
                "OpenFOAM is unavailable: blockMesh is not on PATH or the "
                "example case has no Allrun"
            )
        print("OpenFOAM is unavailable; continuing with gridfoam.", flush=True)
        skipped.append("openfoam")
        run_of = False

    rows: list[Row] = []
    failed: list[dict[str, str]] = []
    for resolution in args.resolution:
        label = resolution_label(resolution)
        if run_of:
            print(f"[openfoam] cpu {label}", flush=True)
            try:
                rows.append(run_openfoam(args, resolution, output))
            except (subprocess.CalledProcessError, RuntimeError) as exc:
                failed.append({"solver": "openfoam", "resolution": label})
                print(f"[openfoam] {label} failed: {exc}", flush=True)
        for device in devices:
            print(f"[gridfoam] {device} {label}", flush=True)
            try:
                rows.append(run_gridfoam(args, device, resolution, output))
            except (subprocess.CalledProcessError, FileNotFoundError) as exc:
                failed.append(
                    {
                        "solver": "gridfoam",
                        "device": device,
                        "resolution": label,
                    }
                )
                print(f"[gridfoam] {device} {label} failed: {exc}", flush=True)

    csv_path = output / "cells_vs_time.csv"
    write_rows(csv_path, rows)
    plot_cells_vs_time(csv_path, output / "cells_vs_time.png")
    (output / "summary.json").write_text(
        json.dumps(
            {
                "requested_devices": args.devices,
                "completed_devices": devices,
                "resolutions": [resolution_label(r) for r in args.resolution],
                "skipped": skipped,
                "failed": failed,
                "results": rows,
            },
            indent=2,
        )
    )
    print(f"Results: {csv_path}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
