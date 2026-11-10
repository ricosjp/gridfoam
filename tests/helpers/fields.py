"""Synthetic fields used by finite-volume tests."""

from __future__ import annotations

import torch
from torch import Tensor

from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.interface import IGrid
from gridfoam.meta.config import PatchName
from gridfoam.meta.enums import BoundaryKind
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import PhlowerDimensionTensor, dimless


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
    centres = grid.cell_centers
    data = slope * centres[:, 0]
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


def scalar_dimension() -> PhlowerDimensionTensor:
    """Dimensionless ``dimensionSet`` used by manufactured scalars."""
    return dimless
