"""Helpers shared by boundary-condition implementations."""

from __future__ import annotations

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.enums import BoundaryKind
from gridfoam.utils.broadcast import broadcast_to
from gridfoam.utils.safe import safe_unit_vector, small_like


def blend_boundary(
    field: CellField,
    patch: PatchFaces,
    fraction: Float[Tensor, " Fp *f"],
    ref_v: Float[Tensor, " Fp *s"],
    ref_g: Float[Tensor, " Fp *s"],
) -> Float[Tensor, " Fp *s"]:
    """Boundary face value ``f * ref_v + (1 - f) * (psi_O + |d| * ref_g)``.

    Parameters
    ----------
    field : CellField
        Field supplying the owner value ``psi_O``.
    patch : PatchFaces
        Boundary side whose owner cells and distances are used.
    fraction : Tensor
        Value fraction ``f``.
    ref_v : Tensor
        Reference value.
    ref_g : Tensor
        Reference gradient.

    Returns
    -------
    Tensor
        Boundary face value on ``patch``.
    """
    psi_O = field.data[patch.adj_cells]
    f = broadcast_to(fraction, psi_O)
    d = broadcast_to(patch.mag_d, psi_O)
    return f * ref_v + (1.0 - f) * (psi_O + d * ref_g)


def unit_area_normal(
    Sf: Float[Tensor, " Fp 3"], mag_Sf: Float[Tensor, " Fp"]
) -> Float[Tensor, " Fp 3"]:
    """Outward unit normal.  Zero-area faces stay zero.

    Parameters
    ----------
    Sf : Tensor
        Area vectors.
    mag_Sf : Tensor
        Area magnitudes.

    Returns
    -------
    Tensor
        Outward unit normal, with zero-area faces left at zero.
    """
    return torch.where(
        (mag_Sf > 0)[:, None], safe_unit_vector(Sf), torch.zeros_like(Sf)
    )


def ref_for_face(
    fraction: Float[Tensor, " Fp *f"],
    internal: Float[Tensor, " Fp *s"],
    face: Float[Tensor, " Fp *s"],
    distance: Float[Tensor, " Fp"],
) -> tuple[Float[Tensor, " Fp *s"], Float[Tensor, " Fp *s"]]:
    """Invert ``blend_boundary`` for a known face value.

    ``blend_boundary`` assembles

    ``psi_b = f * ref_v + (1 - f) * (psi_O + |d| * ref_g)``.

    This returns the ``(ref_v, ref_g)`` that recover ``face`` as
    ``psi_b`` for the given ``fraction`` and owner value ``internal``.
    A positive fraction puts the explicit part in ``ref_v``; a zero
    fraction puts it in ``ref_g`` (symmetry / slip components whose
    ``snGradTransformDiag`` weight is zero).

    Parameters
    ----------
    fraction : Tensor
        Value fraction ``f``.
    internal : Tensor
        Owner value ``psi_O``.
    face : Tensor
        Face value recovered as ``psi_b``.
    distance : Tensor
        Owner-to-face distance ``|d|``.

    Returns
    -------
    ref_v : Tensor
        Explicit value used when ``fraction`` is positive.
    ref_g : Tensor
        Explicit gradient used when ``fraction`` is zero.
    """
    weight = broadcast_to(fraction, internal)
    explicit = face - (1.0 - weight) * internal
    # when fraction is zero, explicit equals to psi_b - psi_O
    # ref_g = (psi_b - psi_O) / |d|
    span = broadcast_to(distance, internal)
    safe_span = torch.where(span != 0, span, torch.ones_like(span))
    ref_g = torch.where(
        weight == 0, explicit / safe_span, torch.zeros_like(explicit)
    )
    # when fraction is non-zero, explicit equals to psi_b - (1-f) * psi_O
    # assert ref_g is zero, ref_v = (psi_b - (1-f) * psi_O) / f
    safe_weight = torch.where(weight != 0, weight, torch.ones_like(weight))
    ref_v = torch.where(
        weight != 0, explicit / safe_weight, torch.zeros_like(explicit)
    )

    return ref_v, ref_g


def patch_fraction(
    field: CellField, patch: PatchFaces, fill: float
) -> Float[Tensor, " Fp"]:
    """Return a patch fraction of shape ``(F_patch,)`` filled with ``fill``.

    Parameters
    ----------
    field : CellField
        Field whose dtype and device the fraction follows.
    patch : PatchFaces
        Boundary side that sets the length ``F_patch``.
    fill : float
        Value written into every entry.

    Returns
    -------
    Tensor
        Fraction of shape ``(F_patch,)`` filled with ``fill``.
    """
    return torch.full(
        (patch.num_faces,),
        fill,
        dtype=field.data.dtype,
        device=field.data.device,
    )


def patch_zero(field: CellField, patch: PatchFaces) -> Float[Tensor, " Fp *s"]:
    """Return a zero reference of shape ``(F_patch, *shape)``.

    Parameters
    ----------
    field : CellField
        Field whose component shape, dtype and device are copied.
    patch : PatchFaces
        Boundary side that sets the length ``F_patch``.

    Returns
    -------
    Tensor
        Zeros of shape ``(F_patch, *shape)``.
    """
    return torch.zeros(
        (patch.num_faces, *field.component_shape),
        dtype=field.data.dtype,
        device=field.data.device,
    )


def zero_gradient_coefficients(
    field: CellField, patch: PatchFaces
) -> tuple[Tensor, Tensor, Tensor]:
    """Return zero mixed coefficients with the field's component shape."""
    return (
        patch_fraction(field, patch, 0.0),
        patch_zero(field, patch),
        patch_zero(field, patch),
    )


def patch_value(
    field: CellField,
    patch: PatchFaces,
    value: Float[Tensor, ...],
) -> Float[Tensor, " Fp ..."]:
    """Expand uniform or per-face values to shape ``(F_patch, *shape)``.

    Parameters
    ----------
    field : CellField
        Field whose component shape sets the expansion.
    patch : PatchFaces
        Boundary side that sets the length ``F_patch``.
    value : Tensor
        Uniform ``[*shape]`` or per-face ``[F_patch, *shape]`` values.

    Returns
    -------
    Tensor
        ``value`` expanded to ``(F_patch, *shape)``.
    """
    shape = (patch.num_faces, *field.component_shape)
    if tuple(value.shape) == shape:
        return value
    return value.expand(shape).contiguous()


def validate_boundary_shape(
    value: Tensor, field: CellField, patch: PatchFaces, what: str
) -> None:
    """Accept a uniform ``[*shape]`` or per-face ``[F_patch, *shape]`` value.

    Parameters
    ----------
    value : Tensor
        Candidate uniform or per-face value.
    field : CellField
        Field whose component shape is required.
    patch : PatchFaces
        Boundary side that sets ``F_patch``.
    what : str
        Name of ``value`` used in the error message.

    Raises
    ------
    ValueError
        ``value`` matches neither the component shape nor the per-face
        shape.
    """
    shape = tuple(value.shape)
    if shape != field.component_shape and shape != (
        patch.num_faces,
        *field.component_shape,
    ):
        raise ValueError(
            f"{what} shape {shape} does not match field {field.name!r} "
            + f"component shape {field.component_shape} "
            + f"(or per-face {(patch.num_faces, *field.component_shape)})"
        )


def axial_gradient(
    patch: PatchFaces, gradient: Float[Tensor, " Fp *s"]
) -> Float[Tensor, " Fp *s"]:
    """Gradient along the face axis from a wall-normal ``gradient``.

    A cut face keeps its background axis, so its normal gradient is the
    axial component ``|n . e_axis|`` times the wall-normal one.  The flux
    ``|Sf| |n . e_axis| gradient`` then sums to the wall area times
    ``gradient``.  Domain faces are returned unchanged.

    Parameters
    ----------
    patch : PatchFaces
        Boundary side the gradient belongs to.
    gradient : Tensor
        Outward wall-normal gradient, shape ``(F_patch, *shape)``.

    Returns
    -------
    Tensor
        Outward gradient along each face axis, same shape.
    """
    if patch.kind is not BoundaryKind.IMMERSED:
        return gradient
    return gradient * broadcast_to(patch.axis_cosine, gradient)


def wall_normal_distance(patch: PatchFaces) -> Float[Tensor, " Fp"]:
    """Distance from each adjacent cell center to the wall, floored.

    ``|d . n|`` on cut faces and ``|d|`` on domain faces, kept above a
    small multiple of the dtype resolution.

    Parameters
    ----------
    patch : PatchFaces
        Boundary side.

    Returns
    -------
    Tensor
        Positive distances, shape ``(F_patch,)``.
    """
    distance = (
        patch.wall_law_distance
        if patch.kind is BoundaryKind.IMMERSED
        else patch.mag_d
    )
    return torch.maximum(distance, small_like(distance))
