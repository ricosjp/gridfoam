"""Run selection and OpenFOAM observations without requiring an installation."""

import shutil
from pathlib import Path

import pytest
from experiments.re_vs_cd import run
from experiments.re_vs_cd.openfoam_diagnostics import (
    ensure_openfoam_diagnostic_csvs,
    read_samples,
)


@pytest.mark.parametrize(
    "coeffs",
    [
        "Cd      : 3 (pressure: 1 viscous: 2)\n"
        "Cl : -1 (pressure: 0 viscous: -1)",
        "Cd: 3 1 2 0\nCd(f): 1.5 1 0.5 0\nCl: -1 0 -1 0",
    ],
)
def test_openfoam_formats_keep_pressure_and_viscosity(
    tmp_path: Path, coeffs: str
):
    rows = "".join(
        f"GAMG:  Solving for {k}, Initial residual = {r}, "
        "Final residual = 1e-8, No Iterations 2\n"
        for k, r in [
            ("Ux", 0.1),
            ("Uy", 0.3),
            ("Uz", 0.2),
            ("p", 0.5),
            ("p", 0.01),
        ]
    )
    log = tmp_path / "log.pimpleFoam"
    log.write_text(f"Time = 0.025\n{rows}{coeffs}\nEnd\n")
    assert read_samples(log) == [run.Sample(0.025, 3, 1, 2, -1, 0.3, 0.5)]
    log.write_text(f"Time = 1\n{rows}End\n")
    with pytest.raises(ValueError, match="force"):
        read_samples(log)


def test_grid_runs_three_matching_pairs(tmp_path: Path):
    args = run.parse_args(
        [
            "--study",
            "grid",
            "--cases",
            "cube",
            "--re",
            "5",
            "--solver",
            "all",
            "--output",
            str(tmp_path),
        ]
    )
    jobs = run.plan(args)
    assert len(jobs) == 6
    assert {t.mesh for t, s in jobs} == {"coarse", "medium", "fine"}
    assert len({t.directory(tmp_path, s) for t, s in jobs}) == 6
    assert {s for _, s in jobs} == {"gridfoam", "openfoam"}
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "args", [["--re", "0"], ["--re", "nan"], ["--steps", "-1"]]
)
def test_invalid_problem_rejected(args: list[str]):
    with pytest.raises(SystemExit):
        run.parse_args(args)


def test_output_refuses_to_replace_an_existing_case(tmp_path: Path):
    args = run.parse_args(
        ["--cases", "sphere", "--re", "10", "--output", str(tmp_path)]
    )
    trial, solver = run.plan(args)[0]
    target = trial.directory(tmp_path, solver)
    target.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        run.execute(trial, solver, tmp_path, "cpu")


def test_planning_does_not_create_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    monkeypatch.setattr(
        "sys.argv",
        ["run", "--study", "grid", "--dry-run", "--output", str(tmp_path)],
    )
    run.main()
    text = capsys.readouterr().out
    assert "cylinder/gridfoam/re_100  PIMPLE" in text
    assert "sphere/gridfoam/re_100  SIMPLE" in text
    assert not list(tmp_path.iterdir())


@pytest.mark.slow
@pytest.mark.parametrize("solver", ["gridfoam", "openfoam"])
@pytest.mark.parametrize("re", [20, 100])
def test_short_solver_run(tmp_path: Path, solver: str, re: int):
    """Both paths must produce forces but neither can claim a result yet."""
    trial = run.Trial(
        run.parameters().by_name("cylinder"), re, "comparison", "coarse", 2
    )
    if solver == "openfoam" and not shutil.which("blockMesh"):
        pytest.skip("OpenFOAM unavailable")
    assert run.execute(trial, solver, tmp_path, "cpu").status == "short history"
    output = trial.directory(tmp_path, solver)
    assert (output / "summary.json").is_file()
    assert len((output / "history.csv").read_text().splitlines()) == 3
    if solver == "openfoam":
        assert ensure_openfoam_diagnostic_csvs(output)
