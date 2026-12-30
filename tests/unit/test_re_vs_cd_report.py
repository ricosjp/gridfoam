"""Exercise the single plot entry point against saved solver summaries."""

import csv
import json
from pathlib import Path

import pytest
from experiments.re_vs_cd import plot, run
from experiments.re_vs_cd.plotting.diagnostics import history_start


def record(
    root: Path,
    solver: str,
    cd: float,
    mesh: str = "medium",
    steps: int = 101,
    shape: str = "sphere",
    re: float = 10,
) -> None:
    trial = run.Trial(run.parameters().by_name(shape), re, mesh, steps)
    target = trial.directory(root, solver)
    target.mkdir(parents=True)
    history = [
        run.Sample(i, cd, 1, cd - 1, 0, 1e-9, 1e-9) for i in range(1, steps + 1)
    ]
    run._save(trial, solver, target, history, 100, run.assess(history))


def rows(root: Path, view: str = "medium") -> list[dict[str, str]]:
    with (root / "plots" / view / "report.csv").open() as f:
        return list(csv.DictReader(f))


def test_one_report_for_solvers_and_correlation(tmp_path: Path):
    record(tmp_path, "gridfoam", 3)
    record(tmp_path, "openfoam", 4)
    record(tmp_path, "gridfoam", 5, "coarse")
    old_run = tmp_path / "comparison/medium/sphere/gridfoam/re_10"
    old_run.mkdir(parents=True)
    (old_run / "summary.json").write_text("invalid")
    plot.main(["--output", str(tmp_path)])
    gf, of = rows(tmp_path)
    assert float(gf["delta_openfoam_pct"]) == pytest.approx(-25)
    assert not of["delta_openfoam_pct"]
    assert float(gf["pressure"]) == 1
    for row, cd in ((gf, 3), (of, 4)):
        ref = float(row["reference"])
        assert ref == pytest.approx(4.25839)
        assert float(row["delta_correlation_pct"]) == pytest.approx(
            100 * (cd / ref - 1)
        )
    assert (tmp_path / "plots/medium/re_vs_cd.png").is_file()
    assert (tmp_path / "plots/medium/sphere.png").is_file()
    assert not (tmp_path / "plots/grid").exists()
    assert not (tmp_path / "plots/coarse").exists()
    assert not (tmp_path / "plots/medium/diagnostics").exists()


def test_all_shapes_and_filters(tmp_path: Path):
    for name in ("sphere", "cylinder", "cube"):
        for re in (1, 10, 20):
            record(tmp_path, "gridfoam", 20 / re + 1, shape=name, re=re)
    plot.main(["drag", "--output", str(tmp_path)])
    saved = rows(tmp_path)
    assert len(saved) == 9
    assert all(bool(r["reference"]) == (r["shape"] != "cube") for r in saved)
    assert all(not r["delta_openfoam_pct"] for r in saved)
    selected = plot.load_runs(tmp_path, cases=["sphere"], re=[1, 20])
    assert [r["re"] for r in selected] == [1, 20]


def test_unconverged_points_are_diagnostic_only(tmp_path: Path):
    record(tmp_path, "gridfoam", 4, steps=5)
    record(tmp_path, "openfoam", 4, steps=5)
    plot.main(["--output", str(tmp_path)])
    for row in rows(tmp_path):
        assert row["status"] == "short history"
        assert not row["cd"] and not row["delta_openfoam_pct"]
        assert not row["delta_correlation_pct"]
        assert float(row["reference"]) == pytest.approx(4.25839)
    plot.main(["diagnostics", "--output", str(tmp_path)])
    assert (tmp_path / "plots/medium/diagnostics/sphere_re_10.png").is_file()


def test_diagnostics_backfill_saved_openfoam_log_once(tmp_path: Path):
    record(tmp_path, "openfoam", 4)
    folder = tmp_path / "runs/medium/sphere/openfoam/re_10"
    log = folder / "log.simpleFoam"
    solves = "".join(
        f"GAMG: Solving for {field}, Initial residual = 1e-4, "
        "Final residual = 1e-6, No Iterations 3\n"
        for field in ("Ux", "Uy", "Uz", "p")
    )
    log.write_text(
        f"Time = 1\n{solves}time step continuity errors : sum local = 1e-7, "
        "global = -1e-9, cumulative = -1e-9\n"
    )
    plot.main(["diagnostics", "--output", str(tmp_path)])
    assert (
        tmp_path / "plots/medium/diagnostics/sphere_re_10_solver.png"
    ).is_file()
    info = folder / "solver_info.csv"
    assert info.is_file() and (folder / "continuity_error.csv").is_file()
    original = info.read_bytes()
    log.write_text("Time = 1\n" + solves.replace("1e-4", "1e-3"))
    plot.main(["diagnostics", "--output", str(tmp_path)])
    assert info.read_bytes() == original


def test_grid_is_explicit_and_uses_each_solvers_own_finest_mesh(tmp_path: Path):
    record(tmp_path, "gridfoam", 4)
    record(tmp_path, "gridfoam", 5, "fine")
    record(tmp_path, "openfoam", 6)
    record(tmp_path, "openfoam", 6, "fine")
    plot.main(["grid", "--output", str(tmp_path)])
    gf, of, fine, _ = rows(tmp_path, "grid")
    assert float(gf["delta_fine_pct"]) == pytest.approx(-20)
    assert float(of["delta_fine_pct"]) == pytest.approx(0)
    assert fine["cells"] == "100" and not fine["delta_fine_pct"]
    assert (tmp_path / "plots/grid/sphere_re_10.png").is_file()
    assert not (tmp_path / "plots/medium").exists()


def test_grid_needs_two_levels_for_one_solver(tmp_path: Path):
    record(tmp_path, "openfoam", 3)
    record(tmp_path, "gridfoam", 3, "coarse")
    with pytest.raises(ValueError, match="two meshes"):
        plot.main(["grid", "--output", str(tmp_path)])


def test_refuse_to_pair_mismatched_settings(tmp_path: Path):
    record(tmp_path, "gridfoam", 4)
    record(tmp_path, "openfoam", 4, steps=102)
    with pytest.raises(ValueError, match="Incompatible"):
        plot.load_runs(tmp_path)


def test_legacy_gridfoam_runs_use_zero_spacing(tmp_path: Path):
    record(tmp_path, "gridfoam", 3, "medium")
    record(tmp_path, "openfoam", 4, "medium")
    trial = run.Trial(run.parameters().by_name("sphere"), 10, "medium", 101)
    target = trial.directory(tmp_path, "gridfoam")
    path = target / "summary.json"
    info = json.loads(path.read_text())
    assert info.pop("n_cells_between_levels") == 1
    path.write_text(json.dumps(info))
    with pytest.raises(FileExistsError, match="incompatible"):
        run._completed(trial, "gridfoam", target, "cpu")
    assert plot.load_runs(tmp_path)[0]["n_cells_between_levels"] == 0
    record(tmp_path, "gridfoam", 4, "fine")
    with pytest.raises(ValueError, match="Inconsistent Fluxel spacing"):
        plot.load_runs(tmp_path, mesh=None)


def test_only_openfoam_does_not_get_a_self_comparison(tmp_path: Path):
    record(tmp_path, "openfoam", 3, "coarse")
    with pytest.raises(FileNotFoundError, match="No completed runs"):
        plot.load_runs(tmp_path)
    plot.main(["--output", str(tmp_path), "--mesh", "coarse"])
    assert not rows(tmp_path, "coarse")[0]["delta_openfoam_pct"]


def test_unpaired_slices_are_not_compared(tmp_path: Path):
    record(tmp_path, "openfoam", 3)
    record(tmp_path, "gridfoam", 3, "coarse")
    with pytest.raises(ValueError, match="No matching"):
        plot.main(["slices", "--output", str(tmp_path)])


def test_all_plots_use_one_mesh_and_only_slice_matching_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    for mesh in ("coarse", "medium"):
        record(tmp_path, "gridfoam", 4, mesh)
        record(tmp_path, "openfoam", 5, mesh)
    record(tmp_path, "gridfoam", 3, re=20)
    calls = []

    def capture(folder: Path, group: dict, planes: list[str], **options: bool):
        calls.append((folder, group["gridfoam"]["re"], planes, options))

    monkeypatch.setattr(plot.slices, "plot", capture)
    plot.main(["all", "--output", str(tmp_path), "--show-edges"])
    folder = tmp_path / "plots/medium"
    assert (folder / "re_vs_cd.png").is_file()
    assert (folder / "diagnostics/sphere_re_10.png").is_file()
    assert (folder / "diagnostics/sphere_re_20.png").is_file()
    [(output, re, planes, options)] = calls
    assert output == folder / "slices"
    assert re == 10 and planes == ["xy", "xz"] and options["show_edges"]
    assert not (tmp_path / "plots/grid").exists()
    assert not (tmp_path / "plots/coarse").exists()


def test_refuse_a_mislabeled_mesh(tmp_path: Path):
    record(tmp_path, "gridfoam", 3)
    path = next(tmp_path.rglob("summary.json"))
    info = json.loads(path.read_text())
    info["context"]["level"] += 1
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Incompatible"):
        plot.load_runs(tmp_path)


def test_periodic_drag_uses_the_analysis_window():
    assert history_start("PIMPLE", 120, "cd") == 80
    assert history_start("PIMPLE", 120, "lift") == 1
    assert history_start("PIMPLE", 120, "p") == 0
    assert history_start("SIMPLE", 500, "cd") == 0
