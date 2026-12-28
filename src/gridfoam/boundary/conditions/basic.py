"""Elementary boundary conditions.

Fixed value, fixed gradient, zero gradient, empty, calculated, slip and
no-slip.
"""

from __future__ import annotations

from typing import ClassVar, final, override

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.boundary.conditions.helpers import (
    axial_gradient,
    patch_fraction,
    patch_value,
    patch_zero,
    ref_for_face,
    validate_boundary_shape,
)
from gridfoam.boundary.conditions.interfaces import (
    Evaluation,
    LocalBoundaryCondition,
)
from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.enums import BoundaryConditionType


@final
class DirichletBC(LocalBoundaryCondition):
    """Fixed value on both inflow and outflow faces.

    Attributes
    ----------
    value : torch.Tensor
        Prescribed value, uniform ``[*s]`` or per face ``[Fp, *s]``.
    """

    type: ClassVar[BoundaryConditionType] = BoundaryConditionType.FIXED_VALUE
    fixes_value: ClassVar[bool] = True
    assignable: ClassVar[bool] = False
    binds_value: ClassVar[bool] = True

    value: Tensor

    def __init__(self, value: Tensor):
        self.value = value

    @override
    def evaluate(self, field: CellField, patch: PatchFaces) -> Evaluation:
        value = self.value.to(dtype=field.data.dtype, device=field.data.device)
        validate_boundary_shape(value, field, patch, "dirichlet value")
        return (
            patch_fraction(field, patch, 1.0),
            patch_value(field, patch, value),
            patch_zero(field, patch),
        )


@final
class NeumannBC(LocalBoundaryCondition):
    """Prescribe a gradient along the outward wall normal.

    Attributes
    ----------
    gradient : torch.Tensor
        Change per unit normal distance, uniform ``[*s]`` or per face
        ``[Fp, *s]``. At an immersed wall the extrapolation distance is
        the projection of the cell-to-wall vector onto the wall normal.
    """

    type: ClassVar[BoundaryConditionType] = BoundaryConditionType.FIXED_GRADIENT

    gradient: Tensor

    def __init__(self, gradient: Tensor):
        self.gradient = gradient

    @override
    def evaluate(self, field: CellField, patch: PatchFaces) -> Evaluation:
        grad = self.gradient.to(
            dtype=field.data.dtype, device=field.data.device
        )
        validate_boundary_shape(grad, field, patch, "neumann gradient")
        return (
            patch_fraction(field, patch, 0.0),
            patch_zero(field, patch),
            axial_gradient(patch, patch_value(field, patch, grad)),
        )


@final
class ZeroGradientBC(LocalBoundaryCondition):
    """Zero outward gradient, OpenFOAM ``zeroGradient``.

    The face value is the adjacent cell value.  No gradient is stored,
    which distinguishes this condition from ``fixedGradient`` of zero.
    """

    type: ClassVar[BoundaryConditionType] = BoundaryConditionType.ZERO_GRADIENT

    @override
    def evaluate(self, field: CellField, patch: PatchFaces) -> Evaluation:
        return (
            patch_fraction(field, patch, 0.0),
            patch_zero(field, patch),
            patch_zero(field, patch),
        )


@final
class EmptyBC(LocalBoundaryCondition):
    """OpenFOAM ``empty``: a patch left out of the finite-volume operators.

    Fluxel still builds the faces of a one-cell direction, and this
    condition adds no matrix coefficients.  ``with_empty_patches`` also
    sets their area vectors to zero, the discrete form of
    ``emptyFvPatch::size`` returning zero.  The same patches must be
    ``empty`` on every field.  When refinement has split that direction,
    ``AxisProjectedGrid.collapse_empty_axes`` merges each stack back into
    one cell; the case runner does this for every ``empty`` pair.
    """

    type: ClassVar[BoundaryConditionType] = BoundaryConditionType.EMPTY
    evaluated: ClassVar[bool] = False

    @override
    def evaluate(self, field: CellField, patch: PatchFaces) -> Evaluation:
        return (
            patch_fraction(field, patch, 0.0),
            patch_zero(field, patch),
            patch_zero(field, patch),
        )


@final
class CalculatedBC(LocalBoundaryCondition):
    """Reuse the stored face value for explicit calculations.

    An explicit ``snGrad`` uses ``(psi_b - psi_O) / |d|``. This condition
    cannot supply coefficients for an implicit operator.

    Attributes
    ----------
    value : torch.Tensor
        Initial value to use until the field has evaluated face values.
    """

    type: ClassVar[BoundaryConditionType] = BoundaryConditionType.CALCULATED
    fixes_value: ClassVar[bool] = True
    implicit: ClassVar[bool] = False

    value: Tensor

    def __init__(self, value: Tensor) -> None:
        self.value = value

    @override
    def evaluate(self, field: CellField, patch: PatchFaces) -> Evaluation:
        boundary = field.boundary
        if boundary is not None and boundary.values is not None:
            value = boundary.values.psi.boundary_side(patch.kind, patch.side)[
                patch.idx
            ]
        else:
            value = self.value.to(
                dtype=field.data.dtype, device=field.data.device
            )
        validate_boundary_shape(value, field, patch, "calculated value")
        return (
            patch_fraction(field, patch, 1.0),
            patch_value(field, patch, value),
            patch_zero(field, patch),
        )


@final
class NoSlipBC(LocalBoundaryCondition):
    """Velocity fixed at zero, OpenFOAM ``noSlip``.

    A ``fixedValue`` of the zero vector.  The solution may not overwrite it.
    """

    type: ClassVar[BoundaryConditionType] = BoundaryConditionType.NO_SLIP
    marks_wall: ClassVar[bool] = True
    fixes_value: ClassVar[bool] = True
    assignable: ClassVar[bool] = False

    @override
    def evaluate(self, field: CellField, patch: PatchFaces) -> Evaluation:
        if field.component_shape != (3,):
            raise ValueError("noSlip requires a vector field")
        return (
            patch_fraction(field, patch, 1.0),
            patch_zero(field, patch),
            patch_zero(field, patch),
        )


@final
class SlipBC(LocalBoundaryCondition):
    """Impermeable symmetry constraint, OpenFOAM ``basicSymmetry``.

    The face value is the average of the internal value and its mirror
    through ``I - 2nn``.  Scalars therefore copy the cell.  Their matrix
    coefficient is explicit (``valueInternalCoeffs`` is zero), as is
    ``snGradTransformDiag`` for rank 0.  Vectors and tensors use
    ``|n|`` and ``|n||n|`` as that diagonal.

    Like OpenFOAM ``slip``, it is not assignable: ``constrainHbyA`` must
    retain the impermeable boundary value in the predicted flux.

    Immersed patches mirror with ``PatchFaces.wall_unit_normal`` when
    an STL normal is attached; the mixed linearization distance stays
    ``mag_d`` so the discrete flux geometry is unchanged.
    """

    type: ClassVar[BoundaryConditionType] = BoundaryConditionType.SLIP
    assignable: ClassVar[bool] = False

    @override
    def evaluate(self, field: CellField, patch: PatchFaces) -> Evaluation:
        if patch.num_faces == 0:
            return (
                patch_fraction(field, patch, 0.0),
                patch_zero(field, patch),
                patch_zero(field, patch),
            )
        normal = patch.wall_normal
        internal = field.data[patch.adj_cells]
        if field.is_scalar:
            return (
                patch_fraction(field, patch, 1.0),
                internal,
                torch.zeros_like(internal),
            )
        if field.component_shape == (3,):
            return _vector_mirror(normal, internal, patch.mag_d)
        if field.component_shape == (3, 3):
            return _tensor_mirror(normal, internal, patch.mag_d)
        raise ValueError(
            "slip supports scalar, vector and tensor fields,"
            + f" not shape {field.component_shape}"
        )


def _vector_mirror(
    normal: Float[Tensor, " Fp 3"],
    internal: Float[Tensor, " Fp 3"],
    distance: Float[Tensor, " Fp"],
) -> Evaluation:
    """``(U + (I - 2nn) & U) / 2`` with fraction ``|n|``."""
    fraction = normal.abs()
    projected = (internal * normal).sum(dim=-1, keepdim=True)
    face = internal - projected * normal
    ref_v, ref_g = ref_for_face(fraction, internal, face, distance)
    return fraction, ref_v, ref_g


def _tensor_mirror(
    normal: Float[Tensor, " Fp 3"],
    internal: Float[Tensor, " Fp 3 3"],
    distance: Float[Tensor, " Fp"],
) -> Evaluation:
    """``(T + R & T & R.T()) / 2``, ``R = I - 2nn``, fraction ``|n||n|``."""
    outer = normal[:, :, None] * normal[:, None, :]
    eye = torch.eye(3, dtype=internal.dtype, device=internal.device)
    mirror = eye - 2.0 * outer
    transformed = mirror @ internal @ mirror.transpose(-1, -2)
    face = 0.5 * (internal + transformed)
    magnitude = normal.abs()
    fraction = magnitude[:, :, None] * magnitude[:, None, :]
    ref_v, ref_g = ref_for_face(fraction, internal, face, distance)
    return fraction, ref_v, ref_g
