"""Surface flux, OpenFOAM ``fvc::flux``.

``flux`` interpolates a cell vector and contracts it with the face area
through ``FaceField.dot_Sf``.
"""

from __future__ import annotations

from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.fv.interpolate.interpolate import interpolate
from gridfoam.meta.field_names import PHI


def flux(velocity: CellField) -> FaceField:
    """Area-integrated face flux ``phi = U_f · Sf``.

    Linearly interpolates velocity to faces and contracts with the face
    area vectors (OpenFOAM ``fvc::flux(U)``).

    Parameters
    ----------
    velocity : CellField
        Vector field, component shape ``(3,)``, with a corrected boundary.
        Linear interpolation supplies the internal faces.

    Returns
    -------
    FaceField
        Flux named ``phi``, with dimension ``[velocity] * length**2``.
        A velocity gives volumetric flux; other vector dimensions propagate.
    """
    if velocity.component_shape != (3,):
        raise ValueError(
            "fvc::flux expects a velocity of component shape (3,), "
            + f"got {velocity.component_shape}"
        )
    return interpolate(velocity).dot_Sf().with_name(PHI)
