"""Documentation builds only read benchmark summaries, even on GPU runners."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from docs.source._ext import performance

from tests.profile.benchmark_results import timing_row
from tests.profile.history import export_run, save_run, start_run


def test_ci_only_includes_exported_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local, shared = tmp_path / "runs", tmp_path / "shared"
    monkeypatch.setattr(performance, "RUNS", local)
    monkeypatch.setattr(performance, "PUBLISHED", shared)
    point = timing_row(
        [2.0],
        solver="gridfoam",
        device="cpu",
        resolution=(5, 2, 2),
        n_cells=50,
        n_steps=2,
        solve_times=[1.0],
    )
    for _ in range(2):
        path, run = start_run(local)
        run.update(results=[point], failed=[], skipped=[])
        save_run(path, run)
    app = Mock(outdir=tmp_path)
    app.builder.format = "html"
    assets = tmp_path / "_static"
    assets.mkdir()
    data = assets / "performance-data.js"

    def render() -> list[str]:
        performance._write_data(app, None)
        records = json.loads(data.read_text().split(" = ", 1)[1].rstrip(";\n"))
        return [r["run_id"] for r in records]

    monkeypatch.delenv("CI", raising=False)
    ids = render()
    assert len(ids) == 2
    monkeypatch.setenv("CI", "true")
    assert render() == []
    export_run(ids[0], local, shared)
    assert render() == [ids[0]]


def test_failed_and_non_html_builds_do_not_stage_results(
    tmp_path: Path,
) -> None:
    app = Mock(outdir=tmp_path)
    app.builder.format = "text"
    performance._write_data(app, None)
    app.builder.format = "html"
    performance._write_data(app, RuntimeError("build failed"))
    assert not list(tmp_path.iterdir())


def test_assets_only_load_for_performance_charts() -> None:
    app = Mock()
    performance._assets(app, "index")
    performance._assets(app, "performance/methodology")
    app.add_js_file.assert_not_called()
    performance._assets(app, "performance/history")
    app.add_js_file.assert_any_call("performance-data.js")
