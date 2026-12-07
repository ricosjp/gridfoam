"""Wall treatment of the turbulence fields.

An :class:`~gridfoam.boundary.conditions.wall.IWallCellFunction`
(``epsilonWallFunction`` or ``omegaWallFunction``) fixes the adjacent cell
and that matrix row, as OpenFOAM ``updateCoeffs`` and
``boundaryManipulate`` do, and replaces the production of wall cells by
the wall-shear work. ``nut`` wall functions are evaluated here as well.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import final, override

import torch
from jaxtyping import Float, Int
from torch import Tensor

from gridfoam.boundary.conditions.interfaces import (
    BoundaryInputs,
    IWallCellFunction,
)
from gridfoam.boundary.conditions.wall import wall_cell_values
from gridfoam.boundary.conditions.wall_law import weighted_cell_mean
from gridfoam.boundary.correct import (
    correct_coupled_boundary,
)
from gridfoam.core.fields import CellField, FaceField, require_boundary
from gridfoam.meta.field_names import NUT
from gridfoam.physics.turbulence._fields import extrapolated
from gridfoam.physics.turbulence.interfaces import IFieldBoundary


def correct_wall_cells(
    field: CellField, *, phi: FaceField, nu: CellField, k: CellField
) -> CellField:
    """Evaluate the wall-cell functions from the near-wall layer.

    Parameters
    ----------
    field : CellField
        ``epsilon`` or ``omega`` whose boundary values are evaluated.
    phi : FaceField
        Scalar volume flux used by ``inletOutlet`` patches.
    nu : CellField
        Molecular viscosity read by the wall functions.
    k : CellField
        Turbulent kinetic energy read by the wall functions.

    Returns
    -------
    CellField
        ``field`` after the wall functions and inlet/outlet update.
    """
    # Every wall face reads the same wall-cell values: compute once.
    wall = wall_cell_values(field, nu=nu, k=k)
    cell_values = None
    if wall is not None:
        values, has_wall = wall
        cell_values = torch.where(has_wall, values, field.data)
    return correct_coupled_boundary(
        field, BoundaryInputs(phi=phi, nu=nu, k=k, wall_cell_values=cell_values)
    )


@final
@dataclass(frozen=True)
class WallCellBoundary(IFieldBoundary):
    """Boundary update of ``epsilon`` or ``omega`` with wall functions.

    Attributes
    ----------
    phi : FaceField
        Scalar volume flux used by ``inletOutlet`` patches.
    nu : CellField
        Molecular viscosity read by the wall functions.
    k : CellField
        Turbulent kinetic energy read by the wall functions.
    """

    phi: FaceField
    nu: CellField
    k: CellField

    @override
    def correct(self, field: CellField) -> CellField:
        return correct_wall_cells(field, phi=self.phi, nu=self.nu, k=self.k)


def wall_generation(
    generation: Float[Tensor, " C"],
    velocity: CellField,
    nu: CellField,
    nut: CellField,
    k: CellField,
    transported: CellField,
) -> Float[Tensor, " C"]:
    """Override production in wall cells with the wall-shear work.

    Each wall-cell function face contributes the discrete wall shear
    ``(nu + nut_w) |U_t| / s`` times the log-law velocity gradient
    ``u_k / (kappa y_c)`` at the centroid ``y_c`` of the fluid part of the
    cell, weighted like the wall dissipation, so the two balance in
    equilibrium. A centroid inside the viscous sublayer adds no
    production, as in OpenFOAM. ``nut_w`` is the face value of ``nut``,
    ``U_t`` the tangential velocity relative to the wall and ``s`` the
    axial distance, so a grazing axis stays finite. Cells without a
    weighted face keep ``generation``.

    Parameters
    ----------
    generation : Tensor
        Production kept in cells that have no weighted wall face.
    velocity : CellField
        Velocity used to form the tangential speed relative to the wall.
    nu : CellField
        Molecular viscosity added to the wall eddy viscosity.
    nut : CellField
        Eddy viscosity whose face value enters the wall shear.
    k : CellField
        Turbulent kinetic energy used to form the log-layer weight.
    transported : CellField
        ``epsilon`` or ``omega``, whose boundary lists the wall-cell
        function patches.

    Returns
    -------
    Tensor
        Production, with wall cells replaced by the shear work.
    """
    boundary = transported.boundary
    if boundary is None:
        return generation
    total = torch.zeros_like(generation)
    weight = torch.zeros_like(generation)
    for name, condition in boundary.patches.items():
        if not isinstance(condition, IWallCellFunction):
            continue
        for patch in velocity.grid.patches[name]:
            if patch.num_faces == 0:
                continue
            cells = patch.adj_cells
            normal = patch.wall_normal
            wall_u = require_boundary(velocity).psi.on_patch(patch)
            relative_u = velocity.data[cells] - wall_u
            tangential = (
                relative_u
                - (relative_u * normal).sum(dim=-1, keepdim=True) * normal
            )
            face_nut = require_boundary(nut).psi.on_patch(patch)
            shear = (nu.data[cells] + face_nut) * torch.linalg.vector_norm(
                tangential, dim=-1
            )
            # A snapped cell center has no axial gradient to the wall.
            on_wall = patch.mag_d > 0
            safe_s = torch.where(on_wall, patch.mag_d, torch.ones_like(shear))
            shear = torch.where(
                on_wall, shear / safe_s, torch.zeros_like(shear)
            )
            layer = condition.face_layer(patch, nu=nu, k=k)
            value = layer.weight * shear * condition.log_gradient(layer)
            total = total.index_add(0, cells, value)
            weight = weight.index_add(0, cells, layer.weight)
    mean, has_wall = weighted_cell_mean(total, weight)
    return torch.where(has_wall, mean, generation)


type PinnedCells = tuple[Int[Tensor, " K"], Float[Tensor, " K *s"]]


def pin_wall_cells(
    field: CellField, walls: WallCellBoundary
) -> tuple[CellField, PinnedCells | None]:
    """Write wall-function cell values and return the cells to constrain.

    Parameters
    ----------
    field : CellField
        ``epsilon`` or ``omega``, updated in cells adjacent to a wall.
    walls : WallCellBoundary
        Flux, viscosity and ``k`` read by the wall functions; also
        corrects the boundary of the updated field.

    Returns
    -------
    field : CellField
        The field, with wall-cell values written when a wall-cell
        function is present.
    fixed : tuple of Tensor or None
        Indices and values of the pinned cells, or ``None`` when no
        wall cell is constrained.
    """
    fixed = _wall_fixed_values(field, nu=walls.nu, k=walls.k)
    if fixed is None:
        return field, None
    cells, values = fixed
    updated = field.with_data(field.data.index_copy(0, cells, values))
    return walls.correct(updated), fixed


def _wall_fixed_values(
    field: CellField, *, nu: CellField, k: CellField
) -> PinnedCells | None:
    """Value of every cell with a wall-cell function face."""
    wall = wall_cell_values(field, nu=nu, k=k)
    if wall is None:
        return None
    values, has_wall = wall
    cells = torch.nonzero(has_wall).flatten()
    return cells, values[cells]


def correct_nut_boundary(
    nut: CellField,
    template: CellField | None,
    *,
    velocity: CellField,
    phi: FaceField,
    nu: CellField,
    k: CellField | None,
) -> CellField:
    """Evaluate the configured ``nut`` wall function or extrapolate.

    Parameters
    ----------
    nut : CellField
        Turbulent viscosity whose patch values are evaluated.
    template : CellField or None
        Stored ``nut`` supplying the configured patch conditions;
        without one every patch is zero-gradient.
    velocity : CellField
        Velocity read by ``nutUSpaldingWallFunction``.
    phi : FaceField
        Scalar volume flux used by ``inletOutlet`` patches.
    nu : CellField
        Molecular viscosity read by the wall functions.
    k : CellField or None
        Turbulent kinetic energy read by ``nutkWallFunction``.

    Returns
    -------
    CellField
        ``nut`` with corrected boundary values.

    Raises
    ------
    ValueError
        ``nutkWallFunction`` is configured without ``k``.
    """
    if template is None or template.boundary is None:
        return extrapolated(nut, nut.data, NUT)
    configured = nut.with_boundary_conditions(template.boundary.patches)
    return correct_coupled_boundary(
        configured, BoundaryInputs(phi=phi, velocity=velocity, nu=nu, k=k)
    )
