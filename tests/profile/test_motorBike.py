"""Benchmark and profile entry points of the shared motorBike workload."""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import pytest
import torch
from pyinstrument import Profiler
from pytest_benchmark.fixture import BenchmarkFixture

from gridfoam.meta.config import GridfoamConfig
from tests.profile.benchmark_openfoam import (
    OpenFoamCase,
    openfoam_device_name,
    openfoam_n_procs,
)
from tests.profile.case import (
    TIMING_SCOPE,
    config_id,
    config_payload,
    configure_device,
    load_case,
    peak_memory,
    run_case,
)

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]


class _Timed(Protocol):
    @property
    def solve_s(self) -> float: ...


def _recording[T: _Timed](
    run: Callable[[], T], solve_times: list[float]
) -> Callable[[], T]:
    """Wrap ``run`` so every benchmark round appends its ``solve_s``."""

    def wrapped() -> T:
        result = run()
        solve_times.append(result.solve_s)
        return result

    return wrapped


def _options(request: pytest.FixtureRequest, device: str) -> argparse.Namespace:
    options = request.config.option
    if device != options.device:
        pytest.skip(f"--device {options.device} selects another device")
    return options


def _config(options: argparse.Namespace, device: str) -> GridfoamConfig:
    return load_case(
        options.case_config,
        device,
        options.resolution,
        options.steps,
        options.end_time,
    )


@pytest.mark.benchmark
@pytest.mark.parametrize("device", DEVICES)
def test_benchmark_motorbike(
    benchmark: BenchmarkFixture,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    device: str,
) -> None:
    """Time the motorBike case for the selected backend and device."""
    options = _options(request, device)
    config = _config(options, device)
    resolution = config.fluxel.root_resolution
    n_steps = config.simulator.control.n_steps
    solve_times: list[float] = []
    info: dict[str, object]
    if options.backend == "openfoam":
        if device != "cpu":
            pytest.skip("OpenFOAM runs on CPU only")
        if not OpenFoamCase.available():
            pytest.skip("OpenFOAM is not available")
        case = OpenFoamCase(
            resolution,
            end_time=config.simulator.control.end_time,
            work_dir=tmp_path,
        )
        case.run()
        result = benchmark.pedantic(
            _recording(case.run, solve_times),
            rounds=options.rounds,
            iterations=1,
            warmup_rounds=0,
        )
        n_procs = openfoam_n_procs()
        info = {
            "n_cells": result.n_cells,
            "device": "cpu",
            "cpu_threads": n_procs,
            "device_name": openfoam_device_name(n_procs),
            "torch_version": "",
        }
    else:
        configure_device(device, options.cpu_threads)
        run_case(config)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        result = benchmark.pedantic(
            _recording(lambda: run_case(config), solve_times),
            rounds=options.rounds,
            iterations=1,
            warmup_rounds=0,
        )
        info = {**result.to_dict(), **peak_memory(device)}
    benchmark.extra_info.update(
        {
            **info,
            "solve_s": statistics.fmean(solve_times),
            "solve_times_s": solve_times,
            "backend": options.backend,
            "resolution": list(resolution),
            "n_steps": n_steps,
            "config_id": config_id(config),
            "timing_scope": TIMING_SCOPE,
        }
    )
    assert result.n_cells > 0


@pytest.mark.profile
@pytest.mark.parametrize("device", DEVICES)
def test_profile_motorbike(
    request: pytest.FixtureRequest, tmp_path: Path, device: str
) -> None:
    """Profile the gridfoam workload in time or memory mode."""
    options = _options(request, device)
    config = _config(options, device)
    report_dir = Path(options.report_dir or tmp_path)
    report_dir.mkdir(parents=True, exist_ok=True)
    configure_device(device, options.cpu_threads)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    if options.profile_mode == "time":
        profiler = Profiler()
        profiler.start()
        try:
            result = run_case(config)
        finally:
            profiler.stop()
        (report_dir / "profile.html").write_text(profiler.output_html())
    else:
        result = run_case(config)

    summary: dict[str, object] = {
        **result.to_dict(),
        "config_id": config_id(config),
        "profile_mode": options.profile_mode,
    }
    if device == "cuda":
        summary["cuda_max_memory_allocated_bytes"] = (
            torch.cuda.max_memory_allocated()
        )
        summary["cuda_max_memory_reserved_bytes"] = (
            torch.cuda.max_memory_reserved()
        )
    (report_dir / "config.json").write_text(
        json.dumps(config_payload(config), indent=2)
    )
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    assert result.n_cells > 0
