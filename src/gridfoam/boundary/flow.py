"""Evaluate inlet/outlet boundaries with the current face flux."""

from gridfoam.boundary.conditions.flow import (
    InletOutletBC,
    PressureInletOutletVelocityBC,
)
from gridfoam.boundary.conditions.types import Evaluation, EvaluationKey
from gridfoam.boundary.correct import (
    correct_boundary,
    evaluate_local_boundaries,
)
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
    evaluations = evaluate_local_boundaries(field)
    evaluations.update(_evaluate_inlet_outlet(field, phi))
    return correct_boundary(field, evaluations)


def _evaluate_inlet_outlet(
    field: CellField, phi: FaceField
) -> dict[EvaluationKey, Evaluation]:
    """Evaluate only conditions that depend on the face flux."""
    if field.boundary is None or field.calculated:
        return {}

    evaluations: dict[EvaluationKey, Evaluation] = {}
    for name, condition in field.boundary.patches.items():
        if not isinstance(
            condition, (InletOutletBC, PressureInletOutletVelocityBC)
        ):
            continue
        for patch_side in field.grid.patches[name]:
            if not patch_side.num_faces:
                continue
            evaluations[name, patch_side.kind, patch_side.side] = (
                condition.evaluate(field, patch_side, phi=phi)
            )
    return evaluations
