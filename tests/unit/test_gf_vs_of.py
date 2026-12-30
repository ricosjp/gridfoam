"""Check the paired inputs, time selection and comparisons without solving."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv
from experiments.gf_vs_of import comparison, plot, run
from experiments.gf_vs_of.cases import Case, load_cases
from experiments.utils.slices import cut, point_fields

from gridfoam.meta.config import GridfoamConfig

CASES = load_cases()
BY_NAME = {c.name: c for c in CASES}


def test_yaml_controls_case_selection_and_solvers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    parameters = tmp_path / "parameters.yml"
    parameters.write_text(
        """case:
  - name: new_case
    slice_modes: [xz, yz]
    slice_origin: [1, 2, 3]
    openfoam: false
    gridfoam: true
  - name: reference
    slice_modes: [xy]
    slice_origin: [0, 0, 0]
    openfoam: true
    gridfoam: false
  - name: plot_only
    slice_modes: [xy]
    slice_origin: [0, 0, 0]
    openfoam: false
    gridfoam: false
"""
    )
    case = load_cases(parameters)[0]
    assert case.slice_modes == ("xz", "yz")
    assert case.slice_origin == (1, 2, 3)
    assert case.fields == ("U", "p")
    calls = []

    def record(
        case: Case, solver: str, target: Path, device: str, dry_run: bool
    ) -> None:
        calls.append((case.name, solver))

    monkeypatch.setattr(run, "run", record)
    argv = ["run", "--parameters", str(parameters)]
    monkeypatch.setattr(sys, "argv", argv)
    run.main()
    assert calls == [("new_case", "gridfoam"), ("reference", "openfoam")]
    calls.clear()
    monkeypatch.setattr(
        sys, "argv", [*argv, "--cases", "new_case", "--solver", "openfoam"]
    )
    run.main()
    assert calls == [("new_case", "openfoam")]
    calls.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        [*argv, "--cases", "new_case", "reference", "--exclude", "reference"],
    )
    run.main()
    assert calls == [("new_case", "gridfoam")]
    monkeypatch.setattr(sys, "argv", [*argv, "--exclude", "unknown"])
    with pytest.raises(SystemExit, match="unknown"):
        run.main()


def test_yaml_rejects_ambiguous_runs(tmp_path: Path):
    parameters = tmp_path / "parameters.yml"
    case = BY_NAME["cavity"].model_dump()
    parameters.write_text(json.dumps({"case": [case, case]}))
    with pytest.raises(ValueError, match="Duplicate case"):
        load_cases(parameters)
    parameters.write_text(json.dumps({"case": [dict(case, openfoam="flase")]}))
    with pytest.raises(ValueError, match="openfoam"):
        load_cases(parameters)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_paired_inputs(case: Case, tmp_path: Path):
    data = run.settings(case, tmp_path, "cpu")
    files = run.openfoam_inputs(case, data)
    sim = data["simulator"]
    control = sim["control"]
    assert control["output"]["output_dir"] == str(tmp_path / "outputs")
    assert not any(path.startswith("constant/polyMesh/") for path in files)
    assert not any(path.startswith("VTK/") for path in files)
    block = files["system/blockMeshDict"].decode()
    scale = float(re.findall(r"scale\s+([^;]+);", block)[0])
    vertices = block.split("vertices")[1].split(");")[0]
    points = (
        np.array(
            [
                line.strip(" ()").split()
                for line in vertices.splitlines()
                if line.strip().startswith("(") and line.strip().endswith(")")
            ],
            dtype=float,
        )
        * scale
    )
    fluxel = data["fluxel"]
    expected_spacing = {
        "motorBike_laminar": 1,
        "motorBike_rans": 1,
        "ahmed_body": 2,
        "ahmed_body_rans": 2,
        "cylinder": 1,
    }
    assert fluxel.get("n_cells_between_levels", 0) == expected_spacing.get(
        case.name, 0
    )
    np.testing.assert_allclose(points.min(axis=0), fluxel["domain"]["lower"])
    np.testing.assert_allclose(points.max(axis=0), fluxel["domain"]["upper"])
    resolution = " ".join(map(str, fluxel["root_resolution"]))
    assert f"({resolution}) simpleGrading" in block
    if not case.external:
        assert case.slice_origin[2] == pytest.approx(points[:, 2].mean())

    of_control = files["system/controlDict"].decode()
    for key in ("endTime", "deltaT", "writeControl", "writeInterval"):
        assert re.search(
            rf"^{key}\s+{re.escape(str(control[key]))};", of_control, re.M
        )
    properties = sim["properties"]
    nu = properties["transport"]["nu"]
    transport = files["constant/transportProperties"].decode()
    if case.name == "conduction":
        nu /= properties["boussinesq"]["Pr"]
        assert properties["boussinesq"]["beta"] == 0
    diffusivity = re.findall(r"^(?:nu|DT)\s+(.+);", transport, re.M)[0]
    assert nu == float(diffusivity.split()[-1])
    if case.name == "hagen_poiseuille":
        assert not control["adjustTimeStep"] and control["deltaT"] == 0.05
        assert re.search(r"adjustTimeStep\s+off;", of_control)
    if case.external:
        assert "snappyHexMesh" in [c[0] for c in run.openfoam_commands(case)]
        assert any(name.startswith("constant/triSurface/") for name in files)
        scheme = sim["fvSchemes"]["divSchemes"]["div(phi,U)"]
        of_scheme = files["system/fvSchemes"].decode()
        assert re.search(rf"div\(phi,U\)\s+{scheme};", of_scheme)
    if case.application == "simpleFoam":
        relaxation = files["system/fvSolution"].decode()
        assert "fields { p 0.3; }" in relaxation
        conditions = files["0/include/initialConditions"].decode()
        inlet = sim["conditions"]["U"]["boundary"]["inlet"]["value"]
        speed = float(
            re.findall(r"flowVelocity\s+\((\d+) 0 0\)", conditions)[0]
        )
        assert inlet == [speed, 0, 0]
        ground = sim["conditions"]["U"]["boundary"]["lowerWall"]
        if case.name.startswith("motorBike"):
            assert ground["value"] == inlet
            assert b"maxBoundarySkewness 4;" in files["system/meshQualityDict"]
        else:
            assert ground["type"] == "noSlip"
        assert (
            f"U {0.5 if case.name == 'motorBike_rans' else 0.7};" in relaxation
        )
    if case.name.endswith("_rans"):
        assert properties["turbulence"]["model"] == "kOmegaSST"
        assert b"kOmegaSST" in files["constant/turbulenceProperties"]
        # Selecting fewer plot fields must not change solver inputs.
        pressure_only = case.model_copy(update={"fields": ("p",)})
        assert run.openfoam_inputs(pressure_only, data) == files
    GridfoamConfig.model_validate(data)


def series(folder: Path, case: Case, final: float) -> tuple[Path, Path]:
    gf = folder / "gridfoam/outputs"
    vtk = folder / "openfoam/VTK"
    gf.mkdir(parents=True)
    vtk.mkdir(parents=True)
    (gf / f"{case.name}_cells.pvd").write_text(
        '<VTKFile><DataSet timestep="150" file="new.vtu"/>'
        '<DataSet timestep="45" file="old.vtu"/></VTKFile>'
    )
    files = []
    for step, time in ((3000, final), (900, 45)):
        path = vtk / f"openfoam_{step}.vtm"
        path.write_text(
            f'<VTKFile><DataSet name="internal" file="{step}.vtu"/></VTKFile>'
        )
        files.append({"name": path.name, "time": time})
    (vtk / "openfoam.vtm.series").write_text(json.dumps({"files": files}))
    return gf / "new.vtu", vtk / "3000.vtu"


def test_series_uses_physical_time_not_step_or_file_order(tmp_path: Path):
    case = BY_NAME["cylinder"]
    paths = series(tmp_path, case, 150)
    folders = tmp_path / "gridfoam", tmp_path / "openfoam"
    last = comparison.snapshots(case, *folders, None)
    assert tuple(path for _, path in last) == paths
    assert comparison.snapshots(case, *folders, 45)[1][1].name == "900.vtu"
    with pytest.raises(ValueError, match="no snapshot"):
        comparison.snapshots(case, *folders, 900)


def test_different_transient_times_are_rejected(tmp_path: Path):
    case = BY_NAME["cylinder"]
    series(tmp_path, case, 145)
    with pytest.raises(ValueError, match="different final times"):
        comparison.snapshots(
            case, tmp_path / "gridfoam", tmp_path / "openfoam", None
        )


@pytest.mark.parametrize("mixed", [False, True])
def test_closed_pressure_and_steady_iterations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mixed: bool
):
    case = BY_NAME["heated_cavity"]
    path = tmp_path / case.name
    left, right = series(path, case, 90)
    mesh = pv.ImageData(
        dimensions=(3, 2, 2), spacing=(0.5, 1, 0.1)
    ).cast_to_unstructured_grid()
    mesh.cell_data["U"] = np.array([[1.0, 0, 0], [0.0, 0, 0]])
    mesh.cell_data["p"] = [4.0, 5.0]
    mesh.cell_data["T"] = [0.75, 0.25]
    mesh.save(left)
    mesh.cell_data["p_rgh"] = [-1.0, 0.0]
    mesh.cell_data["p"] = [10.0, -20.0]
    mesh.cell_data["U"] *= -1
    (mesh.extract_cells([1]) + mesh.extract_cells([0])).save(right)
    monkeypatch.setattr(plot, "EXAMPLES", tmp_path)
    if mixed:
        case = case.model_copy(update={"openfoam": False})
        run_path = tmp_path / "runs" / case.name
        run_path.mkdir(parents=True)
        (path / "gridfoam").rename(run_path / "gridfoam")
        (run_path / "gridfoam/completed").touch()
    plot.plot(
        case,
        argparse.Namespace(
            from_examples=not mixed,
            output=tmp_path,
            full_domain=False,
            time=None,
            show_edges=True,
        ),
    )
    dest = tmp_path / "plots" / ("mixed" if mixed else "examples") / case.name
    assert (dest / "xy.png").is_file()
    assert (dest / "xy_velocity.png").is_file()
    with (dest / "metrics.csv").open() as f:
        rows = {row["field"]: row for row in csv.DictReader(f)}
    assert rows["p_rgh"]["saved_examples"] == (
        "openfoam" if mixed else "gridfoam,openfoam"
    )
    assert float(rows["p_rgh"]["mae"]) == 0
    assert float(rows["speed"]["mae"]) == 0
    assert float(rows["vector"]["mae"]) == 1
    assert float(rows["angle"]["mae"]) == 180
    assert rows["angle"]["valid"] == "1"


def test_disabled_solver_prefers_completed_run_and_rejects_partial(
    tmp_path: Path,
):
    case = BY_NAME["cavity"].model_copy(update={"openfoam": False})
    args = argparse.Namespace(output=tmp_path, from_examples=False)
    target = tmp_path / "runs/cavity/openfoam"
    target.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="no completed openfoam"):
        plot.result_folder(case, "openfoam", args)
    (target / "completed.sha256").touch()
    assert plot.result_folder(case, "openfoam", args) == target


def test_solid_exclusion_follows_faces_not_velocity(tmp_path: Path):
    mesh = pv.ImageData(dimensions=(4, 2, 2))
    snapshot = tmp_path / "grid.npz"
    np.savez(
        snapshot,
        cell_centers=mesh.cell_centers().points,
        internal_faces_owner=[0, 1],
        internal_faces_neighbour=[1, 2],
        **{"ap.is_immersed_face": [False, True]},
    )
    np.testing.assert_array_equal(
        comparison.inlet_fluid(mesh, snapshot), [True, True, False]
    )


@pytest.mark.parametrize(("plane", "axis"), [("xy", 2), ("xz", 1), ("yz", 0)])
def test_nonmatching_probe_uses_slice_origin_and_common_fluid(
    plane: str, axis: int
):
    case = BY_NAME["ahmed_body"].model_copy(
        update={"slice_origin": (0.4, 0.3, 0.2)}
    )
    grids = [
        pv.ImageData(dimensions=(n + 1,) * 3, spacing=(1 / n,) * 3)
        for n in (8, 10)
    ]
    for i, mesh in enumerate(grids):
        mesh.cell_data["U"] = np.zeros((mesh.n_cells, 3))
        mesh.cell_data["p"] = mesh.cell_centers().points[:, axis] * i
    cuts = [cut(mesh, plane, case.slice_origin) for mesh in grids]
    for mesh in cuts:
        np.testing.assert_allclose(
            mesh.points[:, axis], case.slice_origin[axis]
        )
    fields = point_fields(grids[0]), point_fields(grids[1])
    values = comparison.differences(
        case, plane, (-0.1, 1.1, 0.4, 0.5), cuts, fields
    )
    assert np.isnan(values["p"][:, [0, -1]]).all()
    np.testing.assert_allclose(values["p"][:, 360], case.slice_origin[axis])
    assert np.isnan(values["angle"]).all()


def test_startup_profile_has_the_correct_walls_and_steady_limit():
    y = np.array([0, 4, 8])
    np.testing.assert_allclose(plot.channel_velocity(y, 1e5), [0, 8, 0])
    assert 7.6 < plot.channel_velocity(y, 200)[1] < 7.7


def test_enabled_solver_always_replaces_its_own_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    case = BY_NAME["cavity"].model_copy(
        update={"gridfoam": True, "openfoam": False}
    )
    parameters = tmp_path / "parameters.yml"
    parameters.write_text(json.dumps({"case": [case.model_dump()]}))
    root = tmp_path / "runs/cavity"
    target = root / "gridfoam"
    reference = root / "openfoam"
    reference.mkdir(parents=True)
    (reference / "completed.sha256").write_text("saved")
    calls = []

    def solve(runner: run.Runner) -> None:
        assert not (target / "completed").exists()
        assert not (target / "old.vtu").exists()
        calls.append((target / "case.yaml").read_bytes())

    monkeypatch.setattr(run.Runner, "run", solve)
    argv = ["run", "--parameters", str(parameters), "--output", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    run.main()
    (target / "old.vtu").touch()
    monkeypatch.setattr(sys, "argv", [*argv, "--dry-run"])
    run.main()
    assert (target / "old.vtu").is_file()
    assert (target / "completed").is_file()
    monkeypatch.setattr(sys, "argv", argv)
    run.main()
    assert len(calls) == 2 and calls[0] == calls[1]
    assert (target / "completed").is_file()
    assert not (target / "completed.sha256").exists()
    assert (reference / "completed.sha256").read_text() == "saved"
    assert set(root.iterdir()) == {target, reference}


def test_openfoam_replaces_partial_run_and_restores_results_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    target = tmp_path / "openfoam"
    target.mkdir()
    (target / "stale").touch()

    def mock_command(command: list[str], **kwargs: object) -> None:
        assert not (target / "stale").exists()
        if command[0] == "checkMesh":
            (target / "log.checkMesh").write_text("Mesh OK.")
        if command[0] == "icoFoam" and fail:
            raise RuntimeError("solver error")

    monkeypatch.setattr(run.subprocess, "run", mock_command)
    fail = False
    run.run(BY_NAME["cavity"], "openfoam", target, "cpu", False)
    (target / "stale").write_text("previous result")
    fail = True
    with pytest.raises(RuntimeError, match="solver error"):
        run.run(BY_NAME["cavity"], "openfoam", target, "cpu", False)
    assert (target / "completed").is_file()
    assert (target / "stale").read_text() == "previous result"
    (failed,) = tmp_path.glob(".openfoam-*/openfoam")
    assert (failed / "log.icoFoam").is_file()
    assert not (failed / "completed").exists()


def test_solver_success_does_not_hide_a_failed_mesh_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    commands = []

    def mock_command(command: list[str], **kwargs: object) -> None:
        commands.append(command[0])
        if command[0] == "checkMesh":
            (tmp_path / "openfoam/log.checkMesh").write_text(
                "Failed 1 mesh checks.\n\nEnd\n"
            )

    monkeypatch.setattr(run.subprocess, "run", mock_command)
    target = tmp_path / "openfoam"
    with pytest.raises(RuntimeError, match="log.checkMesh"):
        run.run(BY_NAME["cavity"], "openfoam", target, "cpu", False)
    assert commands == ["blockMesh", "checkMesh"]
    assert not (target / "completed").exists()


def test_dry_run_validates_without_writing_outputs(tmp_path: Path):
    for case in CASES:
        run.run(case, "gridfoam", tmp_path / "gridfoam", "cpu", True)
    assert not list(tmp_path.iterdir())
