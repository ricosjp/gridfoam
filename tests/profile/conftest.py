"""Command-line options of the motorBike benchmark and profile tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.profile.case import DEFAULT_CONFIG, parse_resolution, positive_int


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the ``motorBike`` option group.

    Parameters
    ----------
    parser : pytest.Parser
        Pytest command-line parser.
    """
    group = parser.getgroup("motorBike")
    group.addoption(
        "--case-config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="gridfoam YAML case of the motorBike workload",
    )
    group.addoption(
        "--backend",
        choices=["gridfoam", "openfoam"],
        default="gridfoam",
        help="solver measured by test_benchmark_motorbike",
    )
    group.addoption(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="device whose parametrization runs",
    )
    group.addoption(
        "--resolution",
        type=parse_resolution,
        default=None,
        help='root resolution override, e.g. "10,4,4"',
    )
    group.addoption(
        "--steps",
        type=positive_int,
        default=None,
        help="fixed number of SIMPLE iterations",
    )
    group.addoption(
        "--end-time", type=float, default=None, help="endTime override"
    )
    group.addoption(
        "--cpu-threads", type=positive_int, default=1, help="torch threads"
    )
    group.addoption(
        "--rounds", type=positive_int, default=1, help="benchmark rounds"
    )
    group.addoption(
        "--profile-mode",
        choices=["time", "memory"],
        default="time",
        help="pyinstrument timing, or a plain run under pytest-memray",
    )
    group.addoption(
        "--report-dir",
        type=Path,
        default=None,
        help="directory for profile reports (default: tmp_path)",
    )
