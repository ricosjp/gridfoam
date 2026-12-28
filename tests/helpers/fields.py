"""Synthetic fields used by finite-volume tests."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import BoundaryKind, DomainBoundaryPatch
from gridfoam.meta.field_names import PHI, field_name
from gridfoam.utils.dimensions import (
    dimless,
    dimVelocity,
    dimViscosity,
    dimVolumetricFlux,
)


def is_empty_patch(grid: IGrid, name: PatchName) -> bool:
    """Whether every block of patch ``name`` has zero area, as ``empty``.

    Parameters
    ----------
    grid : IGrid
        Grid that owns the patch.
    name : PatchName
        Patch looked up in ``grid.patches``.

    Returns
    -------
    bool
        ``True`` for a patch without area, such as a 2-D ``z`` side.
    """
    return all(block.Sf.abs().sum() == 0 for block in grid.patches[name])


def uniform_patches(
    grid: IGrid, condition: BoundaryCondition
) -> dict[PatchName, BoundaryCondition]:
    """``condition`` on every patch with area, ``empty`` on the others.

    Parameters
    ----------
    grid : IGrid
        Grid whose patches are named.
    condition : BoundaryCondition
        Condition shared by every patch with area.

    Returns
    -------
    dict
        Condition of every patch.
    """
    return {
        name: EmptyBC() if is_empty_patch(grid, name) else condition
        for name in grid.patches
    }


def zero_gradient_conditions(
    grid: IGrid,
    special: dict[PatchName, BoundaryCondition] | None = None,
) -> dict[PatchName, BoundaryCondition]:
    """Zero gradient everywhere, empty on z, with ``special`` overrides."""
    overrides = {} if special is None else special
    return {
        name: (
            EmptyBC()
            if name in (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS)
            else overrides.get(name, ZeroGradientBC())
        )
        for name in grid.patches
    }


def uniform_field(grid: IGrid, value: float | list[float]) -> CellField:
    """Dimensionless cell field without prescribed boundary conditions."""
    return CellField.uniform(grid, value, dimless)


def cell_values(grid: IGrid, value: float) -> Tensor:
    """One float64 reference value per cell on the CPU."""
    return torch.full((grid.num_cells,), value, dtype=torch.float64)


def uniform_scalar(grid: IGrid, value: float, *, name: str) -> CellField:
    """Dimensionless scalar with evaluated zero-gradient boundaries."""
    field = CellField.uniform(
        grid,
        value,
        dimless,
        name=field_name(name),
        boundary_conditions=uniform_patches(grid, ZeroGradientBC()),
    )
    return correct_boundary(field)


def uniform_flux(grid: IGrid, value: float = 0.0) -> FaceField:
    """Constant volumetric flux on every face."""
    return FaceField.filled(grid, dimVolumetricFlux, value, name=PHI)


def linear_scalar_field(grid: IGrid, *, slope: float = 1.0) -> CellField:
    """Scalar ``slope * x`` with Dirichlet values on the domain boundary.

    Parameters
    ----------
    grid : IGrid
        Grid that owns the cells.
    slope : float, optional
        Coefficient of the cell-center x coordinate.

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


def uniform_velocity(
    grid: IGrid, value: tuple[float, float, float]
) -> CellField:
    """Velocity ``value`` in every cell with matching Dirichlet patches.

    Patches whose area vectors are all zero get an empty condition.

    Parameters
    ----------
    grid : IGrid
        Grid that owns the cells.
    value : tuple of float
        Velocity vector ``(Ux, Uy, Uz)``.

    Returns
    -------
    CellField
        Corrected vector field named ``U``.
    """
    vector = torch.tensor(value, dtype=grid.dtype, device=grid.device)
    data = vector.expand(grid.num_cells, 3).clone()
    field = CellField(grid, data, dimVelocity, name=field_name("U"))
    patches = uniform_patches(grid, DirichletBC(vector))
    return correct_boundary(field.with_boundary_conditions(patches))


def _dirichlet_scalar(grid: IGrid, data: Tensor, *, name: str) -> CellField:
    """Attach the adjacent-cell value as a Dirichlet condition."""
    field = CellField(grid, data, dimless, name=field_name(name))
    patches: dict[PatchName, DirichletBC | EmptyBC] = {}
    for name_key, blocks in grid.patches.items():
        if is_empty_patch(grid, name_key):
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


def outlet_flux(grid: AxisProjectedGrid, outlet: list[float]) -> FaceField:
    """Zero flux except ``outlet`` on the x+ faces.

    Parameters
    ----------
    grid : AxisProjectedGrid
        Mesh whose x+ patch receives the flux.
    outlet : list of float
        Flux of each x+ face; positive leaves the domain.

    Returns
    -------
    FaceField
        Volumetric flux, zero on every other face.
    """
    phi = FaceField.zeros(grid, dimVolumetricFlux)
    patch = grid.patches[DomainBoundaryPatch.X_PLUS][0]
    domain = phi.domain.clone()
    domain[patch.idx] = torch.tensor(
        outlet, dtype=grid.dtype, device=grid.device
    )
    return phi.with_boundary_side(patch.kind, patch.side, domain)


def exact_patches(
    field: CellField, values: Callable[[Tensor], Tensor] | None
) -> dict[PatchName, BoundaryCondition]:
    """Fix each patch to an exact solution, keeping ``empty`` patches.

    Parameters
    ----------
    field : CellField
        Field whose patches are replaced.
    values : callable or None
        ``values(face_centers)`` gives the fixed face values. ``None``
        gives zero gradient instead.

    Returns
    -------
    dict
        New condition of every patch. A patch without face values, such
        as ``empty``, keeps its condition.
    """
    assert field.boundary is not None
    grid = field.grid
    patches: dict[PatchName, BoundaryCondition] = {}
    for name, condition in field.boundary.patches.items():
        if not condition.evaluated:
            patches[name] = condition
        elif values is None:
            patches[name] = ZeroGradientBC()
        else:
            faces = grid.patches[name][0].face_centers(grid.cell_centers)
            patches[name] = DirichletBC(values(faces))
    return patches
