"""Common boundary flags and the mixed-coefficient result type."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

from jaxtyping import Float
from torch import Tensor

from gridfoam.core.grid._patch_faces import PatchFaces
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import BoundaryConditionType, BoundaryKind, FaceSide

if TYPE_CHECKING:
    from gridfoam.core.fields.cell import CellField

# psi_b = fraction * ref_value + (1 - fraction) * (psi_owner + d * ref_gradient)
Evaluation = tuple[
    Float[Tensor, " Fp *f"], Float[Tensor, " Fp *s"], Float[Tensor, " Fp *s"]
]
EvaluationKey = tuple[PatchName, BoundaryKind, FaceSide]


class BoundaryCondition:
    """Boundary metadata; each concrete condition declares its own inputs."""

    type: ClassVar[BoundaryConditionType]
    # A fixed-value condition ignores the adjacent cell value.
    fixes_value: ClassVar[bool] = False
    # False prevents field assignment from replacing prescribed face values.
    assignable: ClassVar[bool] = True


class LocalBoundaryCondition(BoundaryCondition, ABC):
    """A condition evaluated from its own field, without other fields."""

    @abstractmethod
    def evaluate(self, field: CellField, patch: PatchFaces) -> Evaluation:
        """Return (fraction, ref_value, ref_gradient) for this patch side.

        Parameters
        ----------
        field : CellField
            Field being evaluated.
        patch : PatchFaces
            Boundary side to evaluate.

        Returns
        -------
        Evaluation
            Value fraction, reference value and reference gradient.
        """
