"""Benchmark CSV rows, resolution parsing and the cells-vs-time plot."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pytest

from tests.profile.benchmark_openfoam import openfoam_n_procs
from tests.profile.benchmark_resolution import DEFAULT_RESOLUTIONS, parse_args
from tests.profile.benchmark_results import (
    FIELDS,
    benchmark_row,
    timing_row,
    write_rows,
)
from tests.profile.case import TIMING_SCOPE, parse_resolution, positive_int
from tests.profile.plot_cells_vs_time import plot_cells_vs_time

HEADER = (
    "solver,device,resolution,n_cells,n_steps,mean_s,median_s,stddev_s,"
    "min_s,max_s,rounds,time_per_step_s,solve_s,solve_per_step_s,"
    "cpu_threads,device_name,"
    "torch_version,config_id,timing_scope,solve_median_per_step_s,"
    "solve_stddev_s,process_peak_rss_bytes,cuda_peak_allocated_bytes"
)


def _benchmark_json(path: Path) -> Path:
    payload = {
        "benchmarks": [
            {
                "stats": {
                    "mean": 2.0,
                    "median": 1.5,
                    "stddev": 0.5,
                    "min": 1.0,
                    "max": 3.0,
                    "rounds": 3,
                },
                "extra_info": {
                    "backend": "gridfoam",
                    "device": "cpu",
                    "resolution": [5, 2, 2],
                    "n_cells": 100,
                    "n_steps": 4,
                    "solve_s": 1.2,
                    "cpu_threads": 1,
                    "device_name": "x86_64",
                    "torch_version": "2.6.0",
                    "config_id": "abc",
                    "timing_scope": TIMING_SCOPE,
                },
            }
        ]
    }
    path.write_text(json.dumps(payload))
    return path


@pytest.mark.parametrize("text", ["5,2,2", "5 2 2", " 5, 2 ,2 "])
def test_parse_resolution_accepts_commas_and_spaces(text: str) -> None:
    """Commas and whitespace both separate the three counts."""
    assert parse_resolution(text) == (5, 2, 2)


@pytest.mark.parametrize("text", ["5,2", "5,2,2,2", "5,0,2", "a,b,c", ""])
def test_parse_resolution_rejects_invalid(text: str) -> None:
    """Anything but three positive integers is an argparse error."""
    with pytest.raises(argparse.ArgumentTypeError):
        parse_resolution(text)


def test_positive_int_accepts_a_positive_integer() -> None:
    assert positive_int("3") == 3


@pytest.mark.parametrize("text", ["0", "-1", "x"])
def test_positive_int_rejects_non_positive_or_non_integer(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        positive_int(text)


def test_sweep_resolutions_default_and_repeat() -> None:
    """``--resolution`` is repeatable and defaults to the four-point sweep."""
    assert parse_args([]).resolution == DEFAULT_RESOLUTIONS
    args = parse_args(["--resolution", "1,1,1", "--resolution", "2 2 2"])
    assert args.resolution == [(1, 1, 1), (2, 2, 2)]


@pytest.mark.parametrize("argv", [["openfoam"], ["--openfoam-only"]])
def test_sweep_target_selects_openfoam(argv: list[str]) -> None:
    """The ``openfoam`` target and ``--openfoam-only`` are equivalent."""
    assert parse_args(argv).target == "openfoam"


def test_benchmark_row_reads_stats_and_extra_info(tmp_path: Path) -> None:
    """A pytest-benchmark JSON becomes one row with per-step time."""
    row = benchmark_row(_benchmark_json(tmp_path / "bench.json"))
    assert set(row) == set(FIELDS)
    assert row["solver"] == "gridfoam"
    assert row["resolution"] == "5x2x2"
    assert row["mean_s"] == 2.0
    assert row["rounds"] == 3
    assert row["time_per_step_s"] == pytest.approx(0.5)
    assert row["solve_s"] == pytest.approx(1.2)
    assert row["solve_per_step_s"] == pytest.approx(0.3)


def test_benchmark_row_without_solve_time_leaves_it_empty(
    tmp_path: Path,
) -> None:
    """Older JSON files without ``solve_s`` still load."""
    path = _benchmark_json(tmp_path / "bench.json")
    payload = json.loads(path.read_text())
    del payload["benchmarks"][0]["extra_info"]["solve_s"]
    path.write_text(json.dumps(payload))
    row = benchmark_row(path)
    assert row["solve_s"] == "" and row["solve_per_step_s"] == ""


def test_timing_row_statistics_from_raw_times() -> None:
    """Raw OpenFOAM times produce the same row shape."""
    row = timing_row(
        [1.0, 3.0],
        solver="openfoam",
        device="cpu",
        resolution=(10, 4, 4),
        n_cells=160,
        n_steps=2,
        device_name="OpenFOAM serial",
    )
    assert set(row) == set(FIELDS)
    assert row["mean_s"] == 2.0
    assert row["median_s"] == 2.0
    assert row["min_s"] == 1.0 and row["max_s"] == 3.0
    assert row["time_per_step_s"] == 1.0
    assert row["solve_s"] == ""


def test_timing_row_solve_time_is_the_mean_of_rounds() -> None:
    row = timing_row(
        [4.0, 6.0],
        solver="openfoam",
        device="cpu",
        resolution=(1, 1, 1),
        n_cells=1,
        n_steps=2,
        solve_times=[1.0, 3.0],
    )
    assert row["solve_s"] == 2.0
    assert row["solve_per_step_s"] == 1.0


def test_sweep_cpu_threads_default_to_openfoam_ranks() -> None:
    """CPU gridfoam gets as many threads as OpenFOAM has MPI ranks."""
    assert parse_args([]).cpu_threads == openfoam_n_procs()
    assert parse_args(["--cpu-threads", "2"]).cpu_threads == 2


def test_sweep_openfoam_serial_defaults_to_one_thread() -> None:
    """``--openfoam-serial`` gives gridfoam one thread unless overridden."""
    args = parse_args(["--openfoam-serial"])
    assert args.openfoam_serial
    assert args.cpu_threads == 1
    assert not parse_args([]).openfoam_serial
    serial = parse_args(["--openfoam-serial", "--cpu-threads", "4"])
    assert serial.cpu_threads == 4


def test_timing_row_single_sample_has_zero_stddev() -> None:
    single = timing_row(
        [1.0],
        solver="openfoam",
        device="cpu",
        resolution=(1, 1, 1),
        n_cells=1,
        n_steps=1,
    )
    assert single["stddev_s"] == 0.0


def test_write_rows_header_and_values(tmp_path: Path) -> None:
    """The CSV header matches the smoke output and rows round-trip."""
    path = tmp_path / "nested" / "cells_vs_time.csv"
    row = benchmark_row(_benchmark_json(tmp_path / "bench.json"))
    write_rows(path, [row, {"solver": "openfoam", "device": "cpu"}])
    lines = path.read_text().splitlines()
    assert lines[0] == HEADER
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["n_cells"] == "100"
    assert rows[1]["mean_s"] == ""


def test_plot_cells_vs_time_writes_png(tmp_path: Path) -> None:
    """The plot is written from a tiny CSV without a display."""
    csv_path = tmp_path / "cells_vs_time.csv"
    rows = [
        timing_row(
            [float(n)],
            solver=solver,
            device=device,
            resolution=(n, n, n),
            n_cells=n**3,
            n_steps=1,
            solve_times=[n / 2],
        )
        for solver, device in (("gridfoam", "cpu"), ("openfoam", "cpu"))
        for n in (1, 2)
    ]
    write_rows(csv_path, rows)
    png_path = tmp_path / "plot" / "cells_vs_time.png"
    plot_cells_vs_time(csv_path, png_path)
    assert png_path.read_bytes().startswith(b"\x89PNG")
