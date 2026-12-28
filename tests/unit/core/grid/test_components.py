"""Connectivity follows open faces, including periodic connections."""

from pathlib import Path

import fluxel
import torch
from tests.helpers.grids import immersed_plane_grid, write_immersed_plane

from gridfoam.core.grid.axis_projected import AxisProjectedGrid


def test_wall_disconnects_cells_unless_periodic(tmp_path: Path) -> None:
    grid = immersed_plane_grid(tmp_path, 8, 0.30)
    parts = grid.components
    assert parts is grid.components
    assert parts.first.numel() == 2
    assert not parts.has_singleton
    assert torch.bincount(parts.labels).tolist() == [4, 4]
    manager = fluxel.FluxelManager(
        fluxel.BoundingBox((0.0, 0.0, 0.0), (1.0, 0.1, 0.1)),
        (8, 1, 1),
        0,
        periodic=(True, False, False),
    )
    mesh = manager.build_axis_projected_mesh(
        str(write_immersed_plane(tmp_path, 8, 0.30)), 0, []
    )
    periodic = AxisProjectedGrid.create(
        mesh, dtype=grid.dtype, device=grid.device
    )
    assert periodic.is_immersed.any()
    assert periodic.components.first.tolist() == [0]


def test_cells_alone_on_each_side_of_a_wall(tmp_path: Path) -> None:
    grid = immersed_plane_grid(tmp_path, 2, 0.30)
    assert grid.components.first.tolist() == [0, 1]
    assert grid.components.labels.tolist() == [0, 1]
    assert grid.components.has_singleton
