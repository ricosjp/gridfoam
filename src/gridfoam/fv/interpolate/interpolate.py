"""Cell-to-face interpolation and hanging-node corrections."""

from __future__ import annotations

from typing import final, override

from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.fv.interfaces import IInterpolationOperator
from gridfoam.fv.operators.grad import gauss_linear_faces


@final
class LinearInterpolation(IInterpolationOperator):
    """Linear face interpolation, including hanging-face corrections."""

    @override
    def evaluate(self, field: CellField) -> FaceField:
        return gauss_linear_faces(field)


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
