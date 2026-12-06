"""SnapshotWriter: snapshots and VTK files of a collapsed case mesh.

The refined slip channel is collapsed to one layer, so the writer must
save the merged mesh and its fields, not the Fluxel cells.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyvista as pv
from tests.helpers.cases import refine_centre

from gridfoam.io.snapshot import read_field_snapshot
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.enums import BoundaryKind
from gridfoam.runner.mesh import CaseMesh
from gridfoam.runner.runner import Runner

type CaseFactory = Callable[..., GridfoamConfig]


def _debug_faces(config: GridfoamConfig) -> GridfoamConfig:
    """Copy of ``config`` that also saves face fields."""
    simulator = config.simulator
    control = simulator.control
    output = control.output.model_copy(update={"debug_face": True})
    control = control.model_copy(update={"output": output})
    simulator = simulator.model_copy(update={"control": control})
    return config.model_copy(update={"simulator": simulator})


class TestNumerics:
    """Saved cells and faces match the merged mesh."""

    def test_snapshots_describe_the_merged_mesh(
        self, flow_case: CaseFactory, tmp_path: Path
    ) -> None:
        config = refine_centre(flow_case(resolution=(8, 8, 1), end_time=1))
        Runner(config).run()
        out = tmp_path / "out"
        snapshots = sorted((out / "snapshots").glob("fields_*.npz"))
        assert snapshots
        velocity = read_field_snapshot(snapshots[-1]).cells["U"].values
        assert velocity.shape == (48 + 16 * 4, 3)
        with np.load(out / "snapshots" / "grid_000000.npz") as mesh:
            assert mesh["cell_corners"].shape == (48 + 16 * 4, 8, 3)
        cells = pv.read(sorted(out.glob("*.vtu"))[-1])
        assert cells.n_cells == 48 + 16 * 4
        np.testing.assert_allclose(cells.cell_data["U"], velocity)

    def test_face_snapshots_follow_the_merged_faces(
        self, flow_case: CaseFactory, tmp_path: Path
    ) -> None:
        config = _debug_faces(
            refine_centre(flow_case(resolution=(8, 8, 1), end_time=1))
        )
        mesh = CaseMesh.from_config(config)
        Runner(config).run()
        out = tmp_path / "out"
        faces = pv.read(sorted(out.glob("*.vtp"))[-1])
        grid = mesh.grid
        expected = (
            grid.internal.num_single_faces
            + grid.boundary_side_size(BoundaryKind.DOMAIN)
            + 2 * grid.boundary_side_size(BoundaryKind.IMMERSED)
        )
        assert faces.n_cells == expected
        assert "phi" in faces.cell_data
