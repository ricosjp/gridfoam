"""Baseline timing separates mesh setup, solve work and skipped devices."""

import argparse
from unittest.mock import Mock

import pytest
import torch

from tests.profile import baseline
from tests.profile.case import DEFAULT_CONFIG, CaseResult


def test_cuda_unavailable_has_no_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert baseline.measure(argparse.Namespace(device="cuda")) == {
        "device": "cuda",
        "status": "unavailable",
        "samples": 0,
    }


def test_medians_exclude_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    def sample(seconds: float) -> CaseResult:
        return CaseResult(
            setup_s=seconds + 1,
            mesh_s=seconds,
            solve_s=seconds * 3,
            write_s=0.0,
            linear_iterations=12,
            n_cells=8,
            n_steps=2,
            device="cpu",
            cpu_threads=1,
            device_name="test",
            torch_version="test",
        )

    run = Mock(side_effect=[sample(t) for t in (100, 3, 2, 8, 1, 4)])
    monkeypatch.setattr(baseline, "run_case", run)
    monkeypatch.setattr(baseline, "configure_device", Mock())
    report = baseline.measure(
        argparse.Namespace(
            device="cpu",
            cpu_threads=1,
            case_config=DEFAULT_CONFIG,
            resolution=None,
            steps=2,
            end_time=None,
            rounds=5,
        )
    )
    assert run.call_count == 6
    assert report["mesh_median_s"] == 3
    assert report["setup_median_s"] == 4
    assert report["solve_median_s"] == 9
    assert report["linear_iterations"] == [12] * 5
    assert report["cuda_peak_allocated_bytes"] is None
