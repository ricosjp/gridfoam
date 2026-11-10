"""``AxisProjectedGrid.to`` copies the device and keeps the topology."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.grids import make_grid

from gridfoam.core.fields import CellField
from gridfoam.meta.enums import BoundaryKind
from gridfoam.meta.field_names import VELOCITY
from gridfoam.utils.dimensions import dimVelocity


def test_to_same_device_shares_topology_storage() -> None:
    """A same-device move returns a new grid that shares topology tensors.

    Cell and face counts stay the same. The derived cache is not copied.
    """
    grid = make_grid()
    sentinel = grid.owner[:1]
    grid.cache.cache_lsq_face_idx(sentinel)
    moved = grid.to(grid.device)

    assert moved is not grid
    assert moved.num_cells == grid.num_cells
    assert moved.num_internal_faces == grid.num_internal_faces
    assert moved.boundary_side_size(BoundaryKind.DOMAIN) == (
        grid.boundary_side_size(BoundaryKind.DOMAIN)
    )
    assert moved.boundary_side_size(BoundaryKind.IMMERSED) == (
        grid.boundary_side_size(BoundaryKind.IMMERSED)
    )
    assert torch.equal(moved.owner, grid.owner)
    assert torch.equal(moved.neighbour, grid.neighbour)
    assert moved.owner.data_ptr() == grid.owner.data_ptr()
    assert moved.cell_centers.data_ptr() == grid.cell_centers.data_ptr()
    assert grid.cache.lsq_face_idx is sentinel
    assert moved.cache is not grid.cache
    assert moved.cache.lsq_face_idx is None


def test_to_string_device_matches_torch_device() -> None:
    """``\"cpu\"`` and ``torch.device(\"cpu\")`` select the same device."""
    grid = make_grid()
    from_string = grid.to("cpu")
    from_device = grid.to(torch.device("cpu"))
    assert from_string.device == grid.device
    assert from_device.device == grid.device
    assert torch.equal(from_string.owner, from_device.owner)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_to_cuda_moves_geometry_and_not_existing_fields() -> None:
    """Geometry moves with the grid; an existing field stays where it is."""
    grid = make_grid()
    existing = CellField.zeros(grid, dimVelocity, (3,), name=VELOCITY)
    n_cells = grid.num_cells
    owner_cpu = grid.owner.detach().cpu().clone()
    centers_cpu = grid.cell_centers.detach().cpu().clone()

    moved = grid.to("cuda")
    assert moved is not grid
    assert moved.device.type == "cuda"
    assert grid.device.type == "cpu"
    assert existing.data.device.type == "cpu"
    assert moved.num_cells == n_cells
    assert moved.cell_centers.device == moved.device
    assert moved.owner.device == moved.device
    assert torch.equal(moved.owner.cpu(), owner_cpu)
    assert torch.equal(moved.cell_centers.cpu(), centers_cpu)

    on_device = CellField.zeros(moved, dimVelocity, (3,), name=VELOCITY)
    assert on_device.data.device == moved.device
    again = moved.to("cuda")
    assert again.owner.data_ptr() == moved.owner.data_ptr()
