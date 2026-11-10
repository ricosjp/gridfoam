"""Static meshes reject remesh; a dynamic mesh accepts a translation."""

from __future__ import annotations

from pathlib import Path

import pytest
import pyvista as pv
from tests.integration.algorithms.test_pressure_coupling import flow_case

from gridfoam.runner.mesh import CaseMesh


def _cube_stl(path: Path) -> Path:
    """Write a small closed cube and return its path.

    Parameters
    ----------
    path : pathlib.Path
        Destination ``.stl`` file.

    Returns
    -------
    pathlib.Path
        ``path`` after the cube is saved.
    """
    box = pv.Box(bounds=(0.35, 0.65, 0.35, 0.65, 0.35, 0.65))
    box.triangulate().save(path)
    return path


def test_static_mesh_rejects_remesh(tmp_path: Path) -> None:
    """``remesh`` on a static case names the dynamic-motion requirement."""
    mesh = CaseMesh.from_config(flow_case(tmp_path))
    assert mesh.is_dynamic is False
    with pytest.raises(ValueError, match="dynamic"):
        mesh.remesh()


def test_dynamic_mesh_accepts_a_translation(tmp_path: Path) -> None:
    """Translating a dynamic cube advances the mesh and moves cut faces.

    The mean ``x`` of immersed face centres follows the rigid shift.
    """
    config = flow_case(
        tmp_path,
        resolution=(8, 8, 8),
        upper=(1.0, 1.0, 1.0),
        motion="dynamic",
        mesh_path=_cube_stl(tmp_path / "cube.stl"),
    )
    mesh = CaseMesh.from_config(config)
    assert mesh.is_dynamic is True
    assert int(mesh.grid.is_immersed.sum().item()) > 0
    before = mesh.grid.face_centers[mesh.grid.is_immersed][:, 0].mean()

    updated = mesh.remesh(
        translation=(0.05, 0.0, 0.0), warn_outside_refinement=False
    )

    assert mesh.grid_id == 1
    assert updated is mesh.grid
    after = mesh.grid.face_centers[mesh.grid.is_immersed][:, 0].mean()
    # Axis-projected cut faces lie on grid planes, so the centre shift is
    # the accepted translation snapped to the mesh rather than exactly 0.05.
    assert float(after) > float(before)
