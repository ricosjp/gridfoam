"""Bounding and helper fields of the turbulence transport equations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import final, override

import torch
from jaxtyping import Float
from phlower_tensor import PhlowerDimensionTensor
from torch import Tensor

from gridfoam.boundary.correct import (
    correct_inlet_outlet,
    zero_gradient_field,
)
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.interpolate.weights import linear_face_values
from gridfoam.meta.field_names import (
    FieldName,
)
from gridfoam.physics.turbulence.interfaces import IFieldBoundary
from gridfoam.utils.dimensions import dimViscosity
from gridfoam.utils.safe import small_like


@final
@dataclass(frozen=True)
class InletOutletBoundary(IFieldBoundary):
    """Boundary update with ``inletOutlet`` patches switched by ``phi``.

    Attributes
    ----------
    phi : FaceField
        Scalar volume flux that selects inflow and outflow faces.
    """

    phi: FaceField

    @override
    def correct(self, field: CellField) -> CellField:
        return correct_inlet_outlet(field, self.phi)


def clamp_and_correct(
    field: CellField, floor: float, boundary: IFieldBoundary
) -> CellField:
    """Bound the internal field from below, then correct its boundary.

    As in OpenFOAM ``bound``, a nonpositive cell takes the face average of
    the clamped field around it rather than the floor itself, so one
    undershoot does not turn into a near-zero value.

    Parameters
    ----------
    field : CellField
        Scalar field bounded from below in the internal cells.
    floor : float
        Lower limit, raised to a tiny positive value when positive.
    boundary : IFieldBoundary
        Boundary update applied to the bounded field.

    Returns
    -------
    CellField
        Bounded field with its boundary corrected.
    """
    limit = field.data.new_tensor(floor)
    if floor > 0.0:
        limit = torch.maximum(limit, small_like(field.data))
    clamped = torch.clamp(field.data, min=limit)
    average = torch.maximum(_face_average(field.grid, clamped), limit)
    data = torch.where(field.data > 0, clamped, average)
    return boundary.correct(field.with_data(data))


def _face_average(grid: IGrid, values: Float[Tensor, " C"]) -> Tensor:
    """Area-weighted mean of linearly interpolated internal-face values.

    A cell without internal faces keeps its own value.
    """
    internal = grid.internal
    owner, neighbour = internal.owner_s, internal.neighbour_s
    face = linear_face_values(grid, values)
    area = internal.mag_Sf_s
    total = torch.zeros_like(values)
    total = total.index_add(0, owner, area * face)
    total = total.index_add(0, neighbour, area * face)
    measure = torch.zeros_like(values)
    measure = measure.index_add(0, owner, area)
    measure = measure.index_add(0, neighbour, area)
    has_faces = measure > 0
    safe = torch.where(has_faces, measure, torch.ones_like(measure))
    return torch.where(has_faces, total / safe, values)


def extrapolated(
    like: CellField,
    data: Float[Tensor, " C"],
    name: FieldName,
    dimension: PhlowerDimensionTensor = dimViscosity,
) -> CellField:
    """Scalar field with ``zeroGradient`` on every patch.

    Parameters
    ----------
    like : CellField
        Field whose mesh is copied.
    data : Tensor
        Internal scalar values, one per cell.
    name : FieldName
        Name stored on the returned field.
    dimension : PhlowerDimensionTensor, optional
        Field dimension, defaulting to kinematic viscosity.

    Returns
    -------
    CellField
        New scalar field holding ``data`` and zero-gradient boundaries.
    """
    return zero_gradient_field(like.grid, data, dimension, name=name)


def require_scalar(field: CellField | None, name: FieldName) -> CellField:
    """Return ``field`` when it is a named scalar.

    Parameters
    ----------
    field : CellField, optional
        Candidate transported variable.
    name : FieldName
        Fixed name of the transported variable.

    Returns
    -------
    CellField
        The same field.

    Raises
    ------
    ValueError
        ``field`` is missing, not scalar, or named differently.
    """
    if field is None or not field.is_scalar:
        raise ValueError(f"{name} must be a scalar cell field")
    if field.name != name:
        raise ValueError(f"{name} requires the field name {name}")
    return field
