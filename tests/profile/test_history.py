"""Per-run motorBike results and matching across checkouts."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.profile import benchmark_resolution as sweep
from tests.profile import history
from tests.profile.benchmark_results import timing_row
from tests.profile.case import DEFAULT_CONFIG, config_id, load_case


def _row() -> dict[str, object]:
    return timing_row(
        [3, 2, 10],
        solver="gridfoam",
        device="cpu",
        resolution=(5, 2, 2),
        n_cells=50,
        n_steps=2,
        config_id="same-case",
        solve_times=[2, 1, 9],
    )


def _args(tmp_path: Path) -> list[str]:
    return [
        "--devices",
        "cpu",
        "--resolution",
        "5,2,2",
        "--output",
        str(tmp_path),
        "--without-openfoam",
    ]


def test_repeat_sweep_keeps_both_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        sweep, "run_gridfoam", Mock(side_effect=lambda *_: _row())
    )
    args = _args(tmp_path)
    script = tmp_path / "docs/build/_static/performance-data.js"
    script.parent.mkdir(parents=True)
    script.write_text("empty")
    monkeypatch.setattr(history, "ROOT", tmp_path)
    monkeypatch.setattr(history, "RUNS", tmp_path)
    monkeypatch.delenv("CI", raising=False)
    assert sweep.parse_args(args).rounds == 5
    for _ in range(2):
        assert sweep.main(args) == 0
    paths = list(tmp_path.rglob("summary.json"))
    assert len(paths) == 2
    runs = [json.loads(p.read_text()) for p in paths]
    assert runs[0]["run_id"] != runs[1]["run_id"]
    assert runs[0]["commit"] == runs[1]["commit"]
    for run in runs:
        assert run["run_id"] in script.read_text()
    for path, run in zip(paths, runs, strict=True):
        assert (path.parent / "cells_vs_time.csv").is_file()
        assert (path.parent / "cells_vs_time.png").is_file()
        point = run["results"][0]
        assert point["solve_median_per_step_s"] == 1
        assert point["solve_stddev_s"] > 0


def test_failure_is_recorded_without_publishing_a_timing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        sweep, "run_gridfoam", Mock(side_effect=FileNotFoundError)
    )
    assert sweep.main(_args(tmp_path)) == 1
    run = json.loads(next(tmp_path.rglob("summary.json")).read_text())
    assert run["results"] == []
    assert run["failed"] == [
        {"device": "cpu", "resolution": "5x2x2", "solver": "gridfoam"}
    ]


def test_mesh_identity_uses_contents_across_checkouts(tmp_path: Path) -> None:
    config = load_case(DEFAULT_CONFIG, "cpu", None)
    paths = [tmp_path / "a.obj", tmp_path / "b.obj"]
    for path in paths:
        path.write_bytes(b"same mesh")

    def identity(path: Path) -> str:
        mesh = config.fluxel.model_copy(update={"mesh_path": str(path)})
        return config_id(config.model_copy(update={"fluxel": mesh}))

    assert identity(paths[0]) == identity(paths[1])
    paths[1].write_bytes(b"changed")
    assert identity(paths[0]) != identity(paths[1])


def test_archive_is_explicit_repeatable_and_unique(tmp_path: Path) -> None:
    local, shared = tmp_path / "runs", tmp_path / "docs"
    assert history.load_runs(local, shared) == []
    output, run = history.start_run(local)
    run.update(results=[_row()], failed=[], skipped=[])
    history.save_run(output, run)
    assert history.load_runs(None, shared) == []
    (output / "raw.json").write_text("private data")
    for _ in range(2):
        history.export_run(run["run_id"], local, shared)
    assert [p.name for p in shared.iterdir()] == [run["run_id"] + ".json"]
    assert history.load_runs(local, shared) == [run]
    assert history.load_runs(tmp_path / "other", shared) == [run]
    with pytest.raises(ValueError):
        history.export_run("../runs", local, shared)
    history.save_run(output, {**run, "failed": ["cpu"]})
    with pytest.raises(ValueError):
        history.export_run(run["run_id"], local, shared)
    history.save_run(output, {**run, "dirty": True, "commit": "changed"})
    with pytest.raises(FileExistsError):
        history.export_run(run["run_id"], local, shared)


def test_changes_match_conditions_and_skip_failed_runs(tmp_path: Path) -> None:
    _, run = history.start_run(tmp_path)
    point = _row()
    run.update(results=[point], failed=[], skipped=[])
    old: history.Run = {
        **run,
        "run_id": "earlier",
        "started_at": "2024-01-01",
        "results": [{**point, "solve_median_per_step_s": 0.5}],
    }
    different = {
        **old,
        "run_id": "different",
        "started_at": "2024-02-01",
        "cpu": "another machine",
    }
    assert history.comparisons(run, [old, different]) == [
        ("gridfoam cpu 5x2x2", "earlier", 100.0)
    ]
    assert (
        history.comparisons(run, [different, {**old, "failed": ["cuda"]}]) == []
    )
    for field in (
        "config_id",
        "cpu_threads",
        "device_name",
        "torch_version",
        "n_steps",
        "n_cells",
        "rounds",
    ):
        assert (
            history.comparisons(
                run,
                [{**old, "results": [{**old["results"][0], field: "changed"}]}],
            )
            == []
        )


def test_no_cuda_does_not_turn_into_a_successful_gpu_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        sweep, "available_devices", Mock(side_effect=RuntimeError)
    )
    monkeypatch.setattr(
        sweep.OpenFoamCase, "available", staticmethod(lambda: True)
    )
    monkeypatch.setattr(
        sweep,
        "run_openfoam",
        Mock(return_value={**_row(), "solver": "openfoam"}),
    )
    args = [
        "--devices",
        "cuda",
        "--resolution",
        "5,2,2",
        "--output",
        str(tmp_path),
    ]
    assert sweep.main(args) == 1
    (run,) = history.load_runs(tmp_path, tmp_path / "empty")
    assert run["skipped"] == ["cuda"]
    assert not run["completed_devices"]
