"""Pressure and deviatoric viscous traction on selected boundary patches."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor

from gridfoam.core.fields import CellField, require_boundary
from gridfoam.core.fields.boundary import BoundaryEvaluation
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.enums import BoundaryKind
from gridfoam.utils.safe import safe_unit_vector


@dataclass(frozen=True)
class SurfaceForces:
    """Dimensional forces and moments exerted by fluid on the boundary."""

    pressure_force: Tensor
    viscous_force: Tensor
    pressure_moment: Tensor
    viscous_moment: Tensor

    @property
    def force(self) -> Tensor:
        """Total pressure and viscous force vector."""
        return self.pressure_force + self.viscous_force

    @property
    def moment(self) -> Tensor:
        """Total pressure and viscous moment about the reference point."""
        return self.pressure_moment + self.viscous_moment


def integrate_forces(
    patches: Iterable[PatchFaces],
    pressure: CellField,
    velocity: CellField,
    nu_eff: CellField,
    gradient: Tensor,
    *,
    rho: float,
    center: Tensor,
    surface_integration: bool,
) -> SurfaceForces:
    """Integrate ``rho*p*Sf - rho*nuEff*dev(gradU+gradU.T) @ Sf``.

    Pressure is kinematic. Each immersed normal is oriented along that
    side's ``Sf``, independently of triangle winding or watertightness.
    Both sides contribute their tractions, giving the pressure jump on
    an open sheet. No solid/fluid classification is inferred. With
    surface_integration, use ``n * (n dot Sf)``: the projection in axis i
    covers ``A*abs(n_i)`` and its weight ``abs(n_i)`` gives ``A*n_i**2``.
    Summing the three projections therefore counts the physical area once.

    Boundary gradients keep the cell's tangential derivatives and replace
    its normal derivative with the boundary value/gradient, subtracting
    the tangential increment along the cell-to-boundary displacement.
    At zero-distance faces and faces whose cell is snapped onto the wall
    (``near_boundary``), the cell gradient supplies the derivative.

    Parameters
    ----------
    patches : iterable of PatchFaces
        Boundary sides to integrate.
    pressure : CellField
        Kinematic pressure.
    velocity : CellField
        Velocity.
    nu_eff : CellField
        Effective kinematic viscosity.
    gradient : Tensor
        Cell gradient of velocity.
    rho : float
        Density multiplying the traction.
    center : Tensor
        Reference point for the moments.
    surface_integration : bool
        Use ``n * (n dot Sf)`` on immersed faces.

    Returns
    -------
    SurfaceForces
        Pressure and viscous forces and moments.

    Raises
    ------
    ValueError
        An immersed patch has a non-finite or zero triangle normal.
    """
    pb = require_boundary(pressure).psi
    ub = require_boundary(velocity)
    nub = None
    if nu_eff.boundary is not None and nu_eff.boundary.values is not None:
        nub = nu_eff.boundary.values.psi
    zero = velocity.data.new_zeros(3)
    fp, fv, mp, mv = zero, zero, zero, zero
    for patch in patches:
        if not patch.num_faces:
            continue
        keep, normal, area = _oriented_faces(patch, surface_integration)
        if not keep.any():
            continue
        ids, cells = patch.idx[keep], patch.adj_cells[keep]
        normal, area = normal[keep], area[keep]
        grad_boundary = _wall_velocity_gradient(
            patch, keep, normal, velocity, ub, gradient
        )
        strain = _deviatoric_strain(grad_boundary)
        viscosity = (
            nu_eff.data[cells]
            if nub is None
            else nub.boundary_side(patch.kind, patch.side)[ids]
        )
        pressure_face = pb.boundary_side(patch.kind, patch.side)[ids]
        pressure_force = rho * pressure_face[:, None] * area
        viscous_force = (
            -rho * viscosity[:, None] * torch.einsum("fij,fj->fi", strain, area)
        )
        lever = velocity.grid.cell_centers[cells] + patch.d_vec[keep] - center
        fp = fp + pressure_force.sum(0)
        fv = fv + viscous_force.sum(0)
        mp = mp + torch.linalg.cross(lever, pressure_force).sum(0)
        mv = mv + torch.linalg.cross(lever, viscous_force).sum(0)
    return SurfaceForces(fp, fv, mp, mv)


def _oriented_faces(
    patch: PatchFaces, surface_integration: bool
) -> tuple[Tensor, Tensor, Tensor]:
    """Faces to integrate, their unit normals and their area vectors.

    An immersed normal is the triangle normal turned along ``Sf``; with
    ``surface_integration`` its area vector is ``n * |n dot Sf|``.

    Raises
    ------
    ValueError
        An immersed patch has a non-finite or zero triangle normal.
    """
    area = patch.Sf
    normal = safe_unit_vector(patch.Sf)
    keep = patch.mag_Sf > 0
    if patch.kind is BoundaryKind.DOMAIN:
        return keep, normal, area
    if (
        not torch.isfinite(patch.wall_normal).all()
        or (patch.wall_normal.norm(dim=1) == 0).any()
    ):
        raise ValueError(
            "immersed force integration has invalid triangle normals"
        )
    normal = safe_unit_vector(patch.wall_normal)
    projected_area = (normal * patch.Sf).sum(-1)
    normal = torch.where(projected_area[:, None] < 0, -normal, normal)
    projected_area = projected_area.abs()
    keep = keep & (projected_area > 0)
    if surface_integration:
        area = normal * projected_area[:, None]
    return keep, normal, area


def _wall_velocity_gradient(
    patch: PatchFaces,
    keep: Tensor,
    normal: Tensor,
    velocity: CellField,
    boundary: BoundaryEvaluation,
    gradient: Tensor,
) -> Tensor:
    """Cell gradient with its normal derivative taken from the boundary.

    Domain faces use the boundary gradient coefficients. Immersed faces
    difference the wall value against the cell, after removing the
    tangential increment along the cell-to-wall displacement.
    """
    ids, cells = patch.idx[keep], patch.adj_cells[keep]
    cell_gradient = gradient[cells]
    cell_normal_derivative = torch.einsum("fij,fj->fi", cell_gradient, normal)
    if patch.kind is BoundaryKind.DOMAIN:
        derivative = (
            boundary.gradient_internal.boundary_side(patch.kind, patch.side)[
                ids
            ]
            * velocity.data[cells]
            + boundary.gradient_boundary.boundary_side(patch.kind, patch.side)[
                ids
            ]
        )
    else:
        displacement = patch.d_vec[keep]
        distance = (displacement * normal).sum(-1)
        # A snapped cell holds the wall value, so its difference to the
        # wall carries no derivative.  Its Gauss gradient is no better:
        # it places the wall value on the cut cell face, about half a
        # cell from the true wall.  Use the one-sided gradient from its
        # fluid neighbours instead, as at zero distance.
        usable = (distance > 0) & ~patch.near_boundary[keep]
        denominator = torch.where(usable, distance, torch.ones_like(distance))
        tangential = displacement - distance[:, None] * normal
        increment = torch.einsum("fij,fj->fi", cell_gradient, tangential)
        derivative = (
            boundary.psi.boundary_side(patch.kind, patch.side)[ids]
            - velocity.data[cells]
            - increment
        ) / denominator[:, None]
        if not bool(usable.all()):
            snapped = ~usable
            one_sided = _neighbour_gradient(velocity, cells[snapped])
            cell_gradient = cell_gradient.clone()
            cell_gradient[snapped] = one_sided
            cell_normal_derivative = torch.einsum(
                "fij,fj->fi", cell_gradient, normal
            )
        derivative = torch.where(
            usable[:, None], derivative, cell_normal_derivative
        )
    return (
        cell_gradient
        + (derivative - cell_normal_derivative)[:, :, None] * normal[:, None, :]
    )


def _deviatoric_strain(grad: Tensor) -> Tensor:
    """``grad + grad^T - (2/3) tr(grad) I`` per face."""
    identity = torch.eye(3, dtype=grad.dtype, device=grad.device)
    strain = grad + grad.transpose(-1, -2)
    trace = torch.diagonal(grad, dim1=-2, dim2=-1).sum(-1)
    return strain - (2.0 / 3.0) * trace[:, None, None] * identity


def _neighbour_gradient(velocity: CellField, cells: Tensor) -> Tensor:
    """Least-squares gradient of ``cells`` from coupled neighbours only.

    Only single-sided internal faces enter, so a cell snapped onto an
    immersed wall is differenced against the fluid cells next to it and
    not against the wall value it already holds.  Directions without a
    neighbour (for example an ``empty`` axis) get no gradient.

    Parameters
    ----------
    velocity : CellField
        Vector field, shape ``[C, 3]``.
    cells : Tensor
        Cells whose gradient is needed, shape ``[K]``.

    Returns
    -------
    Tensor
        ``d u_i / d x_j`` of each cell, shape ``[K, 3, 3]``.
    """
    grid = velocity.grid
    internal = grid.internal
    owner, neighbour = internal.owner_s, internal.neighbour_s
    wanted = torch.zeros(grid.num_cells, dtype=torch.bool, device=cells.device)
    wanted[cells] = True
    faces = torch.nonzero(wanted[owner] | wanted[neighbour], as_tuple=True)[0]
    owner, neighbour = owner[faces], neighbour[faces]
    delta = internal.delta_s[faces]
    weight = 1.0 / (delta * delta).sum(-1)
    jump = velocity.data[neighbour] - velocity.data[owner]
    outer = weight[:, None, None] * delta[:, :, None] * delta[:, None, :]
    rhs = weight[:, None, None] * jump[:, :, None] * delta[:, None, :]
    shape = (grid.num_cells, 3, 3)
    normal_matrix = (
        velocity.data.new_zeros(shape)
        .index_add(0, owner, outer)
        .index_add(0, neighbour, outer)
    )
    moments = (
        velocity.data.new_zeros(shape)
        .index_add(0, owner, rhs)
        .index_add(0, neighbour, rhs)
    )
    # grad @ A = sum w (du) d^T, solved with a pseudo-inverse per cell.
    inverse = torch.linalg.pinv(normal_matrix[cells])
    return moments[cells] @ inverse
