"""Use the same on-disk contract as a local run."""

import csv
import json
from pathlib import Path

import pytest
from experiments.re_vs_cd import run
from experiments.re_vs_cd.plot_drag import history_start, report


def record(
    root: Path,
    solver: str,
    cd: float,
    study: str = "comparison",
    mesh: str = "coarse",
    steps: int = 101,
) -> None:
    trial = run.Trial(
        run.parameters().by_name("sphere"), 10, study, mesh, steps
    )
    target = trial.directory(root, solver)
    target.mkdir(parents=True)
    history = [
        run.Sample(i, cd, 1, cd - 1, 0, 1e-9, 1e-9) for i in range(1, steps + 1)
    ]
    run._save(trial, solver, target, history, 100, run.assess(history))


def rows(root: Path, study: str) -> list[dict[str, str]]:
    with (root / study / "report.csv").open() as f:
        return list(csv.DictReader(f))


def test_compare_matched_results_and_ignore_legacy_files(tmp_path: Path):
    record(tmp_path, "gridfoam", 3)
    record(tmp_path, "openfoam", 4)
    (tmp_path / "summary.json").write_text("invalid")
    report(tmp_path, "comparison")
    gf, of = rows(tmp_path, "comparison")
    assert float(gf["delta_pct"]) == pytest.approx(-25)
    assert not of["delta_pct"]
    assert not gf["reference"]
    assert float(gf["pressure"]) == 1
    assert (tmp_path / "comparison" / "sphere.png").is_file()
    assert (tmp_path / "comparison" / "sphere_coarse_re_10.png").is_file()


def test_unconverged_points_are_diagnostic_only(tmp_path: Path):
    record(tmp_path, "gridfoam", 4, "validation", steps=5)
    record(tmp_path, "openfoam", 4, "validation", steps=5)
    report(tmp_path, "validation")
    for row in rows(tmp_path, "validation"):
        assert row["status"] == "short history"
        assert not row["cd"] and not row["delta_pct"]
        assert float(row["reference"]) == pytest.approx(4.25839)


def test_grid_compares_each_solver_to_its_own_finest_mesh(tmp_path: Path):
    record(tmp_path, "gridfoam", 4, "grid")
    record(tmp_path, "gridfoam", 5, "grid", "fine")
    report(tmp_path, "grid")
    coarse, fine = rows(tmp_path, "grid")
    assert float(coarse["delta_pct"]) == pytest.approx(-20)
    assert fine["cells"] == "100" and not fine["delta_pct"]


def test_refuse_to_pair_mismatched_settings(tmp_path: Path):
    record(tmp_path, "gridfoam", 4)
    record(tmp_path, "openfoam", 4, steps=102)
    with pytest.raises(ValueError, match="Incompatible"):
        report(tmp_path, "comparison")


def test_only_openfoam_does_not_get_a_self_comparison(tmp_path: Path):
    record(tmp_path, "openfoam", 3)
    report(tmp_path, "comparison")
    assert not rows(tmp_path, "comparison")[0]["delta_pct"]
    with pytest.raises(FileNotFoundError):
        report(tmp_path, "validation")


def test_grid_without_accepted_results_still_has_histories(tmp_path: Path):
    for mesh in ("coarse", "fine"):
        record(tmp_path, "gridfoam", 3, "grid", mesh, steps=2)
    report(tmp_path, "grid")
    assert all(not r["cd"] for r in rows(tmp_path, "grid"))
    assert (tmp_path / "grid" / "sphere_re_10.png").is_file()


def test_refuse_a_mislabeled_mesh(tmp_path: Path):
    record(tmp_path, "gridfoam", 3)
    path = next(tmp_path.rglob("summary.json"))
    info = json.loads(path.read_text())
    info["context"]["level"] += 1
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Incompatible"):
        report(tmp_path, "comparison")


def test_periodic_drag_uses_the_analysis_window():

    assert history_start("PIMPLE", 120, "cd") == 80
    assert history_start("PIMPLE", 120, "p") == 0
    assert history_start("SIMPLE", 500, "cd") == 0
