"""Profile the motorBike workload per device with pyinstrument or memray.

Each device runs ``test_profile_motorbike`` in a fresh pytest process and
writes its reports to ``outputs/{mode}/{device}``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from tests.profile.case import (
    PROFILE_DIR,
    REPO_DIR,
    add_case_arguments,
    available_devices,
    case_arguments,
)

TARGET = "tests/profile/test_motorBike.py::test_profile_motorbike"
MARKERS = {"cpu": "profile and not gpu", "cuda": "profile and gpu"}


def pytest_command(
    args: argparse.Namespace, device: str, report_dir: Path
) -> list[str]:
    """Command that profiles one device in a fresh process.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line options.
    device : str
        ``"cpu"`` or ``"cuda"``.
    report_dir : Path
        Directory for the reports and the memray capture.

    Returns
    -------
    list of str
        ``python -m pytest`` command.
    """
    command = [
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
        "--device",
        device,
        "--profile-mode",
        args.mode,
        "--report-dir",
        str(report_dir),
        *case_arguments(args),
    ]
    if args.resolution is not None:
        command.extend(["--resolution", ",".join(map(str, args.resolution))])
    if args.mode == "memory":
        command.extend(
            [
                "--memray",
                f"--memray-bin-path={report_dir}",
                "--memray-bin-prefix=host",
            ]
        )
    return command


def memray_flamegraph(report_dir: Path) -> Path:
    """Render the newest memray capture in ``report_dir`` as ``host.html``.

    Parameters
    ----------
    report_dir : Path
        Directory written by ``--memray-bin-path``.

    Returns
    -------
    Path
        Rendered flame graph.

    Raises
    ------
    FileNotFoundError
        No ``.bin`` capture exists.
    """
    captures = sorted(report_dir.glob("*.bin"), key=lambda p: p.stat().st_mtime)
    if not captures:
        raise FileNotFoundError(f"no memray capture in {report_dir}")
    html = report_dir / "host.html"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "memray",
            "flamegraph",
            "--force",
            "--output",
            str(html),
            str(captures[-1]),
        ],
        check=True,
    )
    return html


def main(argv: list[str] | None = None) -> None:
    """Profile each requested device and write a parent summary.

    Parameters
    ----------
    argv : list of str, optional
        Arguments, or ``sys.argv[1:]`` when omitted.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["time", "memory"])
    parser.add_argument(
        "--devices",
        nargs="+",
        choices=["cpu", "cuda"],
        default=["cpu", "cuda"],
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="defaults to tests/profile/outputs/{mode}",
    )
    add_case_arguments(parser)
    args = parser.parse_args(argv)

    output = (args.output or PROFILE_DIR / "outputs" / args.mode).resolve()
    output.mkdir(parents=True, exist_ok=True)
    devices = available_devices(args.devices)
    completed: list[str] = []
    results: dict[str, object] = {}
    for device in devices:
        report_dir = output / device
        report_dir.mkdir(parents=True, exist_ok=True)
        print(f"Profiling {args.mode} on {device}", flush=True)
        subprocess.run(
            pytest_command(args, device, report_dir), cwd=REPO_DIR, check=True
        )
        if args.mode == "memory":
            memray_flamegraph(report_dir)
        results[device] = json.loads((report_dir / "summary.json").read_text())
        completed.append(device)

    (output / "summary.json").write_text(
        json.dumps(
            {
                "mode": args.mode,
                "requested_devices": args.devices,
                "completed_devices": completed,
                "results": results,
            },
            indent=2,
        )
    )
    print(f"Summary: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
