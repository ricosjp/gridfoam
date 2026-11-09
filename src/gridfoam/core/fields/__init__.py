"""Cell, face and boundary fields.

Import from this package. Submodules layer ``face``, ``boundary``, and
``cell``; ``transfer`` remaps cell data between grid snapshots.
"""

from gridfoam.core.fields.boundary import (
    BoundaryEvaluation,
    BoundaryField,
    require_boundary,
    require_implicit_boundary,
)
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.fields.transfer import (
    CellFieldTransfer,
    transfer_cell_fields,
)

__all__ = [
    "BoundaryEvaluation",
    "BoundaryField",
    "CellField",
    "CellFieldTransfer",
    "FaceField",
    "require_boundary",
    "require_implicit_boundary",
    "transfer_cell_fields",
]
