"""Fixed intersection order and replaceable wall geometry."""

from dataclasses import replace
from pathlib import Path

import pytest
import pyvista as pv
import torch
from tests.helpers.grids import immersed_plane_grid, make_grid, refined_grid

from gridfoam.boundary.conditions.basic import DirichletBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.laplacian import laplacian
from gridfoam.utils.dimensions import dimless


def _matrix(grid: AxisProjectedGrid) -> FvMatrix:
    field = CellField.zeros(
        grid,
        dimless,
        boundary_conditions={
            name: DirichletBC(torch.tensor(0.0)) for name in grid.patches
        },
    )
    return laplacian(1.0, correct_boundary(field))


@pytest.mark.parametrize("shape", ["empty", "open", "closed", "refined"])
def test_rebuild_from_parts(tmp_path: Path, shape: str) -> None:
    if shape == "open":
        grid = immersed_plane_grid(tmp_path, 8, 0.3)
    elif shape == "closed":
        body = tmp_path / "body.stl"
        pv.Cube(
            center=(0.5, 0.5, 0.5), x_length=0.4, y_length=0.4, z_length=0.4
        ).triangulate().save(body)
        grid = make_grid(
            (6, 6, 6), upper=(1.0, 1.0, 1.0), empty=(), mesh_path=body
        )
    elif shape == "refined":
        grid = refined_grid()
    else:
        grid = make_grid()

    copy = AxisProjectedGrid.from_parts(
        grid.background, grid.intersections, grid.wall_geometry
    )
    assert copy.cache is not grid.cache
    assert torch.equal(
        copy.internal.single_idx, (~grid.is_immersed).nonzero().flatten()
    )
    assert copy.patches.keys() == grid.patches.keys()
    for name, blocks in grid.patches.items():
        for old, new in zip(blocks, copy.patches[name], strict=True):
            assert old.side == new.side
            assert torch.equal(old.adj_cells, new.adj_cells)
            assert torch.equal(old.anchor_id, new.anchor_id)
            torch.testing.assert_close(old.wall_normal, new.wall_normal)
            torch.testing.assert_close(old.d_vec, new.d_vec)
            torch.testing.assert_close(old.Sf, new.Sf)
    expected, actual = _matrix(grid), _matrix(copy)
    torch.testing.assert_close(actual.diag, expected.diag)
    torch.testing.assert_close(actual.upper, expected.upper)
    torch.testing.assert_close(actual.lower, expected.lower)
    x = grid.cell_centers[:, 0]
    torch.testing.assert_close(actual.flux(x), expected.flux(x))


def test_wall_distances_retain_gradients(tmp_path: Path) -> None:
    grid = immersed_plane_grid(tmp_path, 8, 0.3)
    walls = grid.wall_geometry
    dist = walls.owner.dist.clone().requires_grad_()
    new = replace(walls, owner=replace(walls.owner, dist=dist * 0.5))
    rebuilt = grid.with_wall_geometry(new)
    assert rebuilt.intersections is grid.intersections
    assert rebuilt.background is grid.background
    assert rebuilt.cache is not grid.cache
    name = next(iter(grid.intersections.patch_name_to_id))
    owner = rebuilt.patches[name][0]
    torch.testing.assert_close(owner.mag_d, grid.patches[name][0].mag_d / 2)
    (gradient,) = torch.autograd.grad(owner.mag_d.sum(), dist)
    torch.testing.assert_close(gradient, torch.full_like(dist, 0.5))
    assert rebuilt.neighbour_side_face.dist is walls.neighbour.dist


def test_foreign_or_invalid_wall_data(tmp_path: Path) -> None:
    grid = immersed_plane_grid(tmp_path, 8, 0.3)
    other = immersed_plane_grid(tmp_path, 8, 0.4)
    walls, cuts = grid.wall_geometry, grid.intersections
    with pytest.raises(ValueError, match="different snapshots"):
        AxisProjectedGrid.from_parts(other.background, cuts, walls)
    with pytest.raises(ValueError, match="different snapshots"):
        grid.with_wall_geometry(other.wall_geometry)
    for invalid in (-1.0, float("nan"), float("inf")):
        side = replace(
            walls.owner, dist=torch.full_like(walls.owner.dist, invalid)
        )
        with pytest.raises(ValueError, match="distance"):
            AxisProjectedGrid.from_parts(
                grid.background, cuts, replace(walls, owner=side)
            )
    side = replace(walls.owner, dist=walls.owner.dist.float())
    with pytest.raises(ValueError, match="dtype"):
        AxisProjectedGrid.from_parts(
            grid.background, cuts, replace(walls, owner=side)
        )
