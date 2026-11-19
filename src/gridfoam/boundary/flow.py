"""Evaluate inlet/outlet boundaries with the current face flux."""

from gridfoam.boundary.conditions.types import BoundaryInputs
from gridfoam.boundary.correct import correct_coupled_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField


def correct_inlet_outlet(field: CellField, phi: FaceField) -> CellField:
    """Correct local and flux-dependent conditions using ``phi``.

    Parameters
    ----------
    field : CellField
        Field whose local and flux-dependent conditions are corrected.
    phi : FaceField
        Face flux used by inlet and outlet conditions.

    Returns
    -------
    CellField
        ``field`` after the boundary correction.
    """
    return correct_coupled_boundary(field, BoundaryInputs(phi=phi))
