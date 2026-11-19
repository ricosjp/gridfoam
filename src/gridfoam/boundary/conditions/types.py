"""Boundary-condition contracts and the mixed-coefficient result type.

A :class:`LocalBoundaryCondition` reads only its own field. A
:class:`CoupledBoundaryCondition` also reads other fields, fluxes or model
constants; the caller collects them once in :class:`BoundaryInputs` and
:func:`gridfoam.boundary.correct.correct_coupled_boundary` hands them to
every condition of the field, so no caller dispatches on condition types.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from jaxtyping import Float
from torch import Tensor

from gridfoam.core.grid._patch_faces import PatchFaces
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import BoundaryConditionType, BoundaryKind, FaceSide

if TYPE_CHECKING:
    from gridfoam.core.fields.cell import CellField
    from gridfoam.core.fields.face import FaceField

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
    # True marks the patch as a wall for the wall distance ``y``.
    marks_wall: ClassVar[bool] = False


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


@dataclass(frozen=True)
class BoundaryInputs:
    """Fields, fluxes and constants that coupled conditions may read.

    Every entry is optional. A condition takes what it needs through
    :func:`require_input` and fails with its own name when an entry is
    absent.
    Add an attribute here when a new condition reads a new input.

    Attributes
    ----------
    phi : FaceField, optional
        Face flux that sets inflow and outflow; ``phiHbyA`` inside the
        pressure corrector.
    velocity : CellField, optional
        Velocity.
    nu : CellField, optional
        Molecular kinematic viscosity.
    k : CellField, optional
        Turbulent kinetic energy.
    nut : CellField, optional
        Turbulent viscosity.
    alphat : CellField, optional
        Turbulent thermal diffusivity.
    temperature : CellField, optional
        Temperature.
    qr : FaceField or CellField, optional
        Radiative heat flux.
    gamma_rad : CellField, optional
        P1 radiation diffusivity.
    phi_hby_a : FaceField, optional
        Predicted flux ``phiHbyA``.
    r_at_u : CellField, optional
        Pressure diffusivity ``rAU`` or SIMPLEC ``rAtU``.
    rho : CellField, optional
        Density; omitted for kinematic pressure.
    psi : CellField, optional
        Compressibility.
    pr, prt : float or Tensor, optional
        Laminar and turbulent Prandtl numbers.
    rho_cp_ref : float or Tensor, optional
        Reference volumetric heat capacity.
    sigma : float or Tensor, optional
        Stefan-Boltzmann constant.
    wall_cell_values : Tensor, optional
        Field values with epsilon wall cells already replaced by the
        wall function; computed from ``nu`` and ``k`` when omitted.
    """

    phi: FaceField | None = None
    velocity: CellField | None = None
    nu: CellField | None = None
    k: CellField | None = None
    nut: CellField | None = None
    alphat: CellField | None = None
    temperature: CellField | None = None
    qr: FaceField | CellField | None = None
    gamma_rad: CellField | None = None
    phi_hby_a: FaceField | None = None
    r_at_u: CellField | None = None
    rho: CellField | None = None
    psi: CellField | None = None
    pr: float | Tensor | None = None
    prt: float | Tensor | None = None
    rho_cp_ref: float | Tensor | None = None
    sigma: float | Tensor | None = None
    wall_cell_values: Tensor | None = None


class CoupledBoundaryCondition(BoundaryCondition, ABC):
    """A condition that also reads other fields, fluxes or constants."""

    @abstractmethod
    def evaluate_with(
        self, field: CellField, patch: PatchFaces, inputs: BoundaryInputs
    ) -> Evaluation:
        """Return (fraction, ref_value, ref_gradient) from ``inputs``.

        Parameters
        ----------
        field : CellField
            Field being evaluated.
        patch : PatchFaces
            Boundary side to evaluate.
        inputs : BoundaryInputs
            Everything the caller can supply.

        Returns
        -------
        Evaluation
            Value fraction, reference value and reference gradient.

        Raises
        ------
        ValueError
            An input the condition needs is missing from ``inputs``.
        """


def require_input[V](
    condition: BoundaryCondition, value: V | None, name: str
) -> V:
    """Return an input of ``evaluate_with``, or fail naming the condition.

    Parameters
    ----------
    condition : BoundaryCondition
        Condition that reads the input; its type names the error.
    value : object or None
        The ``BoundaryInputs`` attribute the condition reads.
    name : str
        Its name in the error message.

    Returns
    -------
    object
        ``value``, never ``None``.

    Raises
    ------
    ValueError
        ``value`` is ``None``; the message reads
        ``"<condition type> requires <name>"``.
    """
    if value is None:
        raise ValueError(f"{condition.type.value} requires {name}")
    return value
