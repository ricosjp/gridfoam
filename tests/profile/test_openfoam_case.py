"""OpenFOAM staging patches a temporary copy and never the example."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from tests.profile import benchmark_openfoam
from tests.profile.benchmark_openfoam import (
    OpenFoamCase,
    openfoam_device_name,
    openfoam_n_procs,
    parse_cells,
    parse_execution_time,
    parse_n_subdomains,
    patch_block_mesh,
    patch_end_time,
    read_delta_t,
)

BLOCK_MESH = """\
blocks
(
    hex (0 1 2 3 4 5 6 7) (20 8 8) simpleGrading (1 1 1)
);
"""
CONTROL = """\
application     simpleFoam;
endTime         500;
deltaT          1;
writeInterval   100;
"""


def _example(root: Path) -> Path:
    """Fake ``examples/motorBike_laminar`` with an ``openfoam`` case."""
    case = root / "motorBike_laminar" / "openfoam"
    (case / "system").mkdir(parents=True)
    (case / "constant" / "polyMesh").mkdir(parents=True)
    (case / "0.orig").mkdir()
    (case / "system" / "blockMeshDict").write_text(BLOCK_MESH)
    (case / "system" / "controlDict").write_text(CONTROL)
    (case / "constant" / "transportProperties").write_text("nu 0.1;\n")
    (case / "constant" / "polyMesh" / "points").write_text("()\n")
    (case / "0.orig" / "U").write_text("internalField uniform (20 0 0);\n")
    for script in ("Allrun", "Allclean"):
        (case / script).write_text("#!/bin/sh\n")
        (case / script).chmod(0o755)
    (root / "motorBike_laminar" / "data").mkdir()
    return case


def _snapshot(directory: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def test_patch_block_mesh_replaces_only_the_hex_resolution() -> None:
    patched = patch_block_mesh(BLOCK_MESH, (5, 2, 3))
    assert patched == BLOCK_MESH.replace("(20 8 8)", "(5 2 3)")


def test_patch_end_time_replaces_only_end_time() -> None:
    patched = patch_end_time(CONTROL, 2.0)
    assert patched == CONTROL.replace(
        "endTime         500;", "endTime         2;"
    )


def test_read_delta_t_parses_control_dict() -> None:
    assert read_delta_t(CONTROL) == 1.0


def test_patch_block_mesh_without_hex_block_raises() -> None:
    with pytest.raises(ValueError):
        patch_block_mesh("blocks ();", (1, 1, 1))


def test_patch_end_time_without_end_time_raises() -> None:
    with pytest.raises(ValueError):
        patch_end_time("deltaT 1;", 1.0)


def test_parse_cells_takes_last_count_or_none() -> None:
    """The final ``cells:`` line of checkMesh wins."""
    text = "Mesh stats\n    cells:            20\n...\n    cells:  160\n"
    assert parse_cells(text) == 160
    assert parse_cells("no mesh") is None


def test_parse_n_subdomains_reads_rank_count() -> None:
    text = "numberOfSubdomains 6;\nmethod hierarchical;\n"
    assert parse_n_subdomains(text) == 6
    with pytest.raises(ValueError):
        parse_n_subdomains("method scotch;")


def test_example_rank_count_matches_device_name() -> None:
    """``Allrun`` decomposes the example into six ranks."""
    assert openfoam_n_procs() == 6
    assert openfoam_device_name(6) == "OpenFOAM 6 ranks"


def test_serial_case_uses_one_process_label() -> None:
    """A serial run reports one process and its own device label."""
    assert OpenFoamCase((5, 2, 2)).n_procs == openfoam_n_procs()
    assert OpenFoamCase((5, 2, 2), serial=True).n_procs == 1
    assert openfoam_device_name(1) == "OpenFOAM serial"


def test_parse_execution_time_takes_last_step_or_none() -> None:
    """The last ``ExecutionTime`` of the solver log is its run time."""
    text = (
        "Time = 1\nExecutionTime = 0.69 s  ClockTime = 1 s\n"
        "Time = 2\nExecutionTime = 1.24 s  ClockTime = 1 s\nEnd\n"
    )
    assert parse_execution_time(text) == pytest.approx(1.24)
    assert parse_execution_time("Starting time loop\n") is None


def test_available_requires_block_mesh_and_allrun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing ``blockMesh`` or ``Allrun`` makes OpenFOAM unavailable."""
    case = _example(tmp_path)
    monkeypatch.setattr(benchmark_openfoam.shutil, "which", lambda _: None)
    assert not OpenFoamCase.available(case)
    monkeypatch.setattr(
        benchmark_openfoam.shutil, "which", lambda _: "/bin/blockMesh"
    )
    assert OpenFoamCase.available(case)
    assert not OpenFoamCase.available(tmp_path / "missing")


def test_failed_run_leaves_source_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing Allrun sees patched staged files; the source is untouched."""
    case = _example(tmp_path / "examples")
    before = _snapshot(case.parent)
    commands: list[list[str]] = []
    staged_dirs: list[Path] = []
    seen: dict[str, str] = {}

    def fake_run(
        command: Sequence[str], *, cwd: Path, check: bool
    ) -> subprocess.CompletedProcess[str]:
        commands.append(list(command))
        if list(command) == ["./Allrun"]:
            staged_dirs.append(Path(cwd))
            seen.update(
                block_mesh=(Path(cwd) / "system/blockMeshDict").read_text(),
                control=(Path(cwd) / "system/controlDict").read_text(),
                data=str((Path(cwd).parent / "data").resolve()),
                polyMesh=str((Path(cwd) / "constant/polyMesh").exists()),
            )
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(benchmark_openfoam.subprocess, "run", fake_run)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    staged = OpenFoamCase((5, 2, 2), end_time=3, source=case, work_dir=work_dir)
    with pytest.raises(subprocess.CalledProcessError):
        staged.run()

    assert commands == [["./Allclean"], ["./Allrun"]]
    assert staged_dirs[0].is_relative_to(work_dir)
    assert "(5 2 2) simpleGrading" in seen["block_mesh"]
    assert "endTime         3;" in seen["control"]
    assert seen["data"] == str((case.parent / "data").resolve())
    assert seen["polyMesh"] == "False"
    assert _snapshot(case.parent) == before
    assert list(work_dir.iterdir()) == []


def test_serial_run_passes_serial_flag_to_allrun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``serial=True`` runs ``./Allrun -serial`` on the staged copy."""
    case = _example(tmp_path / "examples")
    commands: list[list[str]] = []

    def fake_run(
        command: Sequence[str], *, cwd: Path, check: bool
    ) -> subprocess.CompletedProcess[str]:
        commands.append(list(command))
        if command[0] == "./Allrun":
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(benchmark_openfoam.subprocess, "run", fake_run)
    staged = OpenFoamCase((5, 2, 2), source=case, serial=True)
    with pytest.raises(subprocess.CalledProcessError):
        staged.run()

    assert commands == [["./Allclean"], ["./Allrun", "-serial"]]
