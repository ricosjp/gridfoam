"""Immersed Dirichlet values on a plane cut.

``immersed_plane_grid`` cuts a channel with one plane. For eight cells,
``theta = 0.3`` leaves every cut face off the cell centre, and
``theta = 0.03`` marks the owner side ``near_boundary``. In both cases
the corrected immersed faces hold the Dirichlet value.
``apply_fixed_cells`` writes that value onto the snapped cells only.
"""

from __future__ import annotations

from pathlib import Path

import torch
from tests.helpers import immersed_plane_grid

from gridfoam.boundary.conditions.basic import DirichletBC, ZeroGradientBC
from gridfoam.boundary.correct import apply_fixed_cells, correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid.interface import IGrid
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import BoundaryKind, DomainBoundaryPatch
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless

_WALL = 0.7


def _wall_name(grid: IGrid) -> PatchName:
    """Return the immersed patch name.

    Parameters
    ----------
    grid : IGrid
        Grid built by ``immersed_plane_grid``.

    Returns
    -------
    PatchName
        The patch that is not a face of the background box.
    """
    return next(
        name
        for name in grid.patches
        if not isinstance(name, DomainBoundaryPatch)
    )


def _dirichlet_wall(grid: IGrid, value: float) -> CellField:
    """Uniform field with ``value`` fixed on the immersed patch.

    Parameters
    ----------
    grid : IGrid
        Cut channel.
    value : float
        Dirichlet value on the wall.

    Returns
    -------
    CellField
        Field after ``correct_boundary``.
    """
    wall = _wall_name(grid)
    prescribed = torch.tensor(value, dtype=grid.dtype, device=grid.device)
    patches = {
        name: DirichletBC(prescribed) if name == wall else ZeroGradientBC()
        for name in grid.patches
    }
    return correct_boundary(
        CellField.uniform(
            grid,
            0.1,
            dimless,
            name=field_name("q"),
            boundary_conditions=patches,
        )
    )


def _near_any(grid: IGrid) -> bool:
    """Whether any immersed patch face is marked near the wall.

    Parameters
    ----------
    grid : IGrid
        Cut channel.

    Returns
    -------
    bool
        ``True`` when some wall face has ``near_boundary``.
    """
    wall = _wall_name(grid)
    return any(bool(block.near_boundary.any()) for block in grid.patches[wall])


def test_cut_exists_and_dirichlet_is_written_on_the_faces(
    tmp_path: Path,
) -> None:
    """A non-snapped cut still stores the Dirichlet value on immersed faces."""
    grid = immersed_plane_grid(tmp_path, 8, 0.3)
    assert grid.boundary_side_size(BoundaryKind.IMMERSED) > 0
    assert not _near_any(grid)
    field = _dirichlet_wall(grid, _WALL)
    assert field.boundary is not None and field.boundary.values is not None
    assert field.boundary.values.fixed_cells.numel() == 0
    for side in (
        field.boundary.values.psi.immersed_owner,
        field.boundary.values.psi.immersed_neighbour,
    ):
        torch.testing.assert_close(side, torch.full_like(side, _WALL))
    applied = apply_fixed_cells(field)
    torch.testing.assert_close(applied.data, field.data)


def test_near_boundary_dirichlet_is_applied_to_the_cell(tmp_path: Path) -> None:
    """``theta = 0.03`` snaps at least one cell to the wall value.

    Observed on the current mesh: the owner side of the single cut is
    ``near_boundary`` and ``apply_fixed_cells`` writes ``0.7`` there.
    The face count itself is not part of the assertion.
    """
    grid = immersed_plane_grid(tmp_path, 8, 0.03)
    assert grid.boundary_side_size(BoundaryKind.IMMERSED) > 0
    assert _near_any(grid)
    field = _dirichlet_wall(grid, _WALL)
    assert field.boundary is not None and field.boundary.values is not None
    fixed = field.boundary.values.fixed_cells
    assert fixed.numel() >= 1
    applied = apply_fixed_cells(field)
    torch.testing.assert_close(
        applied.data[fixed], torch.full_like(applied.data[fixed], _WALL)
    )
    torch.testing.assert_close(
        field.boundary.values.psi.immersed_owner,
        torch.full_like(field.boundary.values.psi.immersed_owner, _WALL),
    )
