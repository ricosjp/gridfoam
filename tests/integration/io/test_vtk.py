"""Snapshot of one step converted to VTK."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import pyvista as pv

from gridfoam.io import (
    export_snapshots,
    start_snapshot_series,
    write_field_snapshot,
    write_fluxel_mesh_snapshot,
)
from gridfoam.io.paths import (
    cells_pvd_path,
    faces_pvd_path,
    field_snapshot_path,
    grid_snapshot_path,
    time_vtp_path,
    time_vtu_path,
)
from gridfoam.meta.config import GridfoamConfig, OutputConfig
from gridfoam.meta.field_names import PHI, PRESSURE, VELOCITY
from gridfoam.runner.runner import Runner

type CaseFactory = Callable[..., GridfoamConfig]


def _write_step(
    config: GridfoamConfig, *, faces: bool
) -> tuple[OutputConfig, int]:
    """Solve one step and save it without the runner's writer.

    Returns
    -------
    output : OutputConfig
        Output settings of the case.
    n_cells : int
        Number of cells of the saved grid.
    """
    case = Runner.from_config(config).prepare()
    state = case.step(1, 1.0, 1.0, 1.0)
    output = config.simulator.control.output
    start_snapshot_series(output)
    write_fluxel_mesh_snapshot(output, case.mesh.fluxel_mesh, 0)
    write_field_snapshot(
        output,
        {VELOCITY: state.velocity, PRESSURE: state.pressure},
        state.index,
        state.time,
        grid_id=0,
        face_fields={PHI: state.phi} if faces else None,
    )
    return output, case.mesh.grid.num_cells


class TestNumerics:
    """Snapshots become VTU/VTP datasets listed in PVD collections."""

    def test_export_writes_cell_files(self, flow_case: CaseFactory) -> None:
        output, n_cells = _write_step(flow_case(), faces=False)
        assert field_snapshot_path(output, 1).is_file()
        assert grid_snapshot_path(output, 0).is_file()
        cell_pvd, face_pvd = export_snapshots(output)
        assert cell_pvd == cells_pvd_path(output)
        assert cell_pvd.is_file()
        assert face_pvd is None
        assert not faces_pvd_path(output).exists()
        vtu = time_vtu_path(output, 1)
        assert vtu.is_file()
        assert not time_vtp_path(output, 1).exists()
        assert vtu.name in cell_pvd.read_text(encoding="utf-8")
        mesh = pv.read(vtu)
        assert mesh.n_cells == n_cells
        assert mesh.cell_data[VELOCITY].shape == (n_cells, 3)
        assert mesh.cell_data[PRESSURE].shape == (n_cells,)

    def test_export_writes_face_files(self, flow_case: CaseFactory) -> None:
        """A face field adds a VTP dataset and its own collection."""
        output, _ = _write_step(flow_case(), faces=True)
        cell_pvd, face_pvd = export_snapshots(output)
        assert face_pvd is not None
        assert face_pvd == faces_pvd_path(output)
        assert face_pvd.is_file()
        assert time_vtu_path(output, 1).is_file()
        vtp = time_vtp_path(output, 1)
        assert vtp.is_file()
        assert vtp.name in face_pvd.read_text(encoding="utf-8")
        assert cell_pvd.is_file()
        assert pv.read(vtp).n_cells > 0


class TestErrorHandling:
    """Invalid export requests leave the saved snapshots untouched."""

    def test_existing_vtk_is_kept_without_overwrite(
        self, flow_case: CaseFactory
    ) -> None:
        output, _ = _write_step(flow_case(), faces=False)
        export_snapshots(output)
        with pytest.raises(FileExistsError):
            export_snapshots(output, overwrite=False)

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            pytest.param({"shrink": 0.0}, "shrink", id="zero-shrink"),
            pytest.param({"shrink": -1.0}, "shrink", id="negative-shrink"),
            pytest.param({"offset": float("nan")}, "offset", id="nan-offset"),
        ],
    )
    def test_invalid_face_geometry(
        self,
        flow_case: CaseFactory,
        options: dict[str, float],
        message: str,
    ) -> None:
        output, _ = _write_step(flow_case(), faces=False)
        with pytest.raises(ValueError, match=message):
            if "shrink" in options:
                export_snapshots(output, shrink=options["shrink"])
            else:
                export_snapshots(output, offset=options["offset"])
        assert not time_vtu_path(output, 1).exists()
