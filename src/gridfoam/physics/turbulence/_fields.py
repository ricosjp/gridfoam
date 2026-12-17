"""Bounding and helper fields of the turbulence transport equations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import final, override

from jaxtyping import Float
from phlower_tensor import PhlowerDimensionTensor
from torch import Tensor

from gridfoam.boundary.correct import (
    correct_inlet_outlet,
    zero_gradient_field,
)
from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.solve import bound
from gridfoam.meta.field_names import (
    FieldName,
)
from gridfoam.physics.turbulence.interfaces import IFieldBoundary
from gridfoam.utils.dimensions import dimViscosity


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

    See :func:`~gridfoam.equation.solve.bound` for the bounding rule.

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
    return boundary.correct(bound(field, floor))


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
