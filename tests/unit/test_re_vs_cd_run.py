"""Run selection and OpenFOAM observations without requiring an installation."""

import csv
import shutil
from pathlib import Path

import pytest
from experiments.re_vs_cd import results, run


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
    continuity = (
        "time step continuity errors : sum local = 2e-6, "
        "global = -1e-7, cumulative = 3e-7"
    )
    log.write_text(f"Time = 0.025\n{rows}{continuity}\n{coeffs}\nEnd\n")
    assert results.collect_openfoam(log) == [
        run.Sample(0.025, 3, 1, 2, -1, 0.3, 0.5)
    ]
    with (tmp_path / "solver_info.csv").open() as stream:
        [info] = csv.DictReader(stream)
    assert float(info["p_initial"]) == 0.5
    assert float(info["p_final"]) == 1e-8
    assert int(info["p_iters"]) == 4
    with (tmp_path / "continuity_error.csv").open() as stream:
        [errors] = csv.DictReader(stream)
    assert float(errors["time"]) == 0.025
    assert float(errors["global"]) == -1e-7
    log.write_text(f"Time = 1\n{rows}End\n")
    with pytest.raises(ValueError, match="force"):
        results.collect_openfoam(log)


def test_grid_runs_three_matching_pairs(tmp_path: Path):
    args = run.parse_args(
        [
            "--mesh",
            "coarse",
            "medium",
            "fine",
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


def test_default_is_one_medium_sweep_of_both_solvers(tmp_path: Path):
    jobs = run.plan(run.parse_args([]))
    paths = {t.directory(tmp_path, s) for t, s in jobs}
    assert len(jobs) == len(paths) == 48
    assert {t.mesh for t, _ in jobs} == {"medium"}
    assert {s for _, s in jobs} == {"gridfoam", "openfoam"}
    assert tmp_path / "runs/medium/cylinder/gridfoam/re_20" in paths
    assert len(run.plan(run.parse_args(["--solver", "gridfoam"]))) == 24


def test_mesh_override_does_not_duplicate_runs():
    args = run.parse_args(
        [
            "--solver",
            "gridfoam",
            "--mesh",
            "medium",
            "medium",
            "--cases",
            "cube",
            "--re",
            "10",
            "10",
        ]
    )
    [(trial, solver)] = run.plan(args)
    assert (trial.mesh, solver) == ("medium", "gridfoam")


def test_shared_results_extend_to_more_meshes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    solved = []

    def simulate(
        trial: run.Trial, target: Path, device: str
    ) -> tuple[list[run.Sample], int]:
        solved.append(trial.mesh)
        target.mkdir(parents=True)
        return [run.Sample(1, 3, 1, 2, 0, 0, 0)], 10

    monkeypatch.setattr(run, "_gridfoam", simulate)
    command = [
        "run",
        "--output",
        str(tmp_path),
        "--solver",
        "gridfoam",
        "--cases",
        "sphere",
        "--re",
        "5",
    ]
    for extra in ([], [], ["--mesh", "coarse", "medium", "fine"]):
        monkeypatch.setattr("sys.argv", [*command, *extra])
        run.main()
    assert solved == ["medium", "coarse", "fine"]
    assert len(list(tmp_path.rglob("summary.json"))) == 3

    for option in (["--device", "cuda"], ["--steps", "2"]):
        monkeypatch.setattr("sys.argv", [*command, *option])
        with pytest.raises(FileExistsError, match="incompatible"):
            run.main()
    history = tmp_path / "runs/medium/sphere/gridfoam/re_5/history.csv"
    history.write_text(history.read_text().splitlines()[0] + "\n")
    monkeypatch.setattr("sys.argv", command)
    with pytest.raises(FileExistsError, match="Incomplete"):
        run.main()
    assert len(solved) == 3


@pytest.mark.parametrize(
    "args", [["--re", "0"], ["--re", "nan"], ["--steps", "-1"]]
)
def test_invalid_problem_rejected(args: list[str]):
    with pytest.raises(SystemExit):
        run.parse_args(args)


def test_output_refuses_to_replace_an_existing_case(tmp_path: Path):
    args = run.parse_args(
        [
            "--solver",
            "gridfoam",
            "--cases",
            "sphere",
            "--re",
            "10",
            "--output",
            str(tmp_path),
        ]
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
        ["run", "--dry-run", "--output", str(tmp_path)],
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
    trial = run.Trial(run.parameters().by_name("cylinder"), re, "coarse", 2)
    if solver == "openfoam" and not shutil.which("blockMesh"):
        pytest.skip("OpenFOAM unavailable")
    assert run.execute(trial, solver, tmp_path, "cpu").status == "short history"
    output = trial.directory(tmp_path, solver)
    assert (output / "summary.json").is_file()
    assert len((output / "history.csv").read_text().splitlines()) == 3
    for name in ("solver_info.csv", "continuity_error.csv"):
        assert len((output / name).read_text().splitlines()) == 3
