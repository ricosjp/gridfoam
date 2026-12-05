"""Synthetic fields used by finite-volume tests."""

from __future__ import annotations

import torch
from torch import Tensor

from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import BoundaryKind
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless, dimViscosity


def linear_scalar_field(grid: IGrid, *, slope: float = 1.0) -> CellField:
    """Scalar ``slope * x`` with Dirichlet values on the domain boundary.

    Parameters
    ----------
    grid : IGrid
        Grid that owns the cells.
    slope : float, optional
        Coefficient of the cell-centre x coordinate.

    Returns
    -------
    CellField
        Corrected scalar field.
    """
    data = slope * grid.cell_centers[:, 0]
    return _dirichlet_scalar(grid, data, name="linear")


def interior_mask(grid: IGrid) -> Tensor:
    """Boolean mask of cells that do not touch a domain boundary.

    Parameters
    ----------
    grid : IGrid
        Grid whose domain patches define the boundary cells.

    Returns
    -------
    torch.Tensor
        ``True`` for interior cells, shape ``[C]``.
    """
    mask = torch.ones(grid.num_cells, dtype=torch.bool, device=grid.device)
    for blocks in grid.patches.values():
        for block in blocks:
            if block.kind is BoundaryKind.DOMAIN and block.Sf.abs().sum() > 0:
                mask[block.adj_cells] = False
    return mask


def _dirichlet_scalar(grid: IGrid, data: Tensor, *, name: str) -> CellField:
    """Attach the adjacent-cell value as a Dirichlet condition."""
    field = CellField(grid, data, dimless, name=field_name(name))
    patches: dict[PatchName, DirichletBC | EmptyBC] = {}
    for name_key, blocks in grid.patches.items():
        if not blocks:
            continue
        if all(block.Sf.abs().sum() == 0 for block in blocks):
            patches[name_key] = EmptyBC()
            continue
        face_value = data[blocks[0].adj_cells]
        patches[name_key] = DirichletBC(face_value)
    return correct_boundary(field.with_boundary_conditions(patches))


def uniform_viscosity(grid: IGrid, value: float, name: str = "nu") -> CellField:
    """Kinematic viscosity with ``value`` on every cell and face.

    Parameters
    ----------
    grid : IGrid
        Grid that owns the cells.
    value : float
        Uniform viscosity.
    name : str, optional
        Field name.

    Returns
    -------
    CellField
        Calculated field whose face values equal the cell values.
    """
    label = field_name(name)
    data = torch.full(
        (grid.num_cells,), value, dtype=grid.dtype, device=grid.device
    )
    faces = FaceField.filled(grid, dimViscosity, value, name=label)
    return CellField.zeros(grid, dimViscosity, name=label).as_calculated(
        data, faces, dimViscosity
    )
