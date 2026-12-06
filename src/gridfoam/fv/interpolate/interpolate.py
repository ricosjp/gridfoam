"""Cell-to-face interpolation and hanging-node corrections."""

from __future__ import annotations

from typing import final, override

from gridfoam.core.fields.boundary import require_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.fv.interfaces import IInterpolationOperator
from gridfoam.fv.interpolate.weights import (
    correct_hanging_values,
    linear_face_values,
)
from gridfoam.fv.operators.grad import gauss_gradient


@final
class LinearInterpolation(IInterpolationOperator):
    """Linear face interpolation, including hanging-face corrections."""

    @override
    def evaluate(self, field: CellField) -> FaceField:
        grid = field.grid
        psi_b = require_boundary(field).psi
        single = linear_face_values(grid, field.data)
        face = psi_b.with_single(single)
        if grid.internal.num_hanging_faces:
            grad = gauss_gradient(grid, face)
            face = face.with_single(correct_hanging_values(grid, single, grad))
        return face


def interpolate(field: CellField) -> FaceField:
    """Linear values on single-sided faces, with the hanging-face correction.

    The owner weight is the grid weight.  On a 2:1 face,
    ``grad_f · (C_f - C_w)`` is added.  ``grad`` is the Green-Gauss
    gradient of these uncorrected face values, as in OpenFOAM
    ``skewCorrected`` with ``gradSchemes`` ``Gauss linear``.
    Boundary sides come from ``field.boundary`` (written by
    ``correct_boundary``). Their internal-face values are ignored.

    Parameters
    ----------
    field : CellField
        Cell values whose boundary has been corrected.
    """
    return LinearInterpolation().evaluate(field)
