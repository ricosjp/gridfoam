"""Boundary-condition contracts and the mixed-coefficient result type.

A :class:`LocalBoundaryCondition` reads only its own field. A
:class:`CoupledBoundaryCondition` also reads other fields, fluxes or model
constants; the caller collects them once in :class:`BoundaryInputs` and
:func:`gridfoam.boundary.correct.correct_coupled_boundary` hands them to
every condition of the field, so no caller dispatches on condition types.
:class:`IWallCellFunction` is the extra contract of a wall function that
fixes the value of every wall-adjacent cell.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from jaxtyping import Float
from torch import Tensor

from gridfoam.boundary.conditions.wall_law import WallLayer
from gridfoam.core.grid.patch_faces import PatchFaces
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
    """Describe how a patch participates in field updates and assembly.

    Use ``LocalBoundaryCondition`` for conditions that read only their
    own field. Use ``CoupledBoundaryCondition`` when evaluation also
    needs other fields, fluxes or model parameters.

    Attributes
    ----------
    type : BoundaryConditionType or str
        Name used in diagnostics. Custom conditions can supply a string.
    fixes_value : bool
        Static OpenFOAM patch classification for time corrections and
        potential-flow initialization. Mixed patches keep this flag
        when the current flux selects a zero gradient.
    assignable : bool
        Whether assigning a field may replace values on this patch.
    marks_wall : bool
        Whether this patch contributes to the wall distance ``y``.
    evaluated : bool
        Whether to evaluate face values. An empty patch contributes zero
        coefficients.
    implicit : bool
        Whether the condition can supply implicit matrix coefficients.
    binds_value : bool
        Whether a caller can supply a face-value tensor from Python.
    """

    type: ClassVar[BoundaryConditionType | str]
    fixes_value: ClassVar[bool] = False
    assignable: ClassVar[bool] = True
    marks_wall: ClassVar[bool] = False
    evaluated: ClassVar[bool] = True
    implicit: ClassVar[bool] = True
    binds_value: ClassVar[bool] = False

    @property
    def adjustable_outflow(self) -> bool:
        """Whether adjustPhi may rescale positive fluxes on this patch."""
        return not self.fixes_value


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
        Precomputed wall-cell values for dissipation or specific
        dissipation. When omitted, the wall function computes them
        from ``nu`` and ``k``.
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


@dataclass(frozen=True)
class MixedHistory:
    """Relaxed coefficients and radiative flux of one patch side."""

    fraction: Tensor
    ref_value: Tensor
    qr: Tensor

    def detach(self) -> MixedHistory:
        """Retain the numerical history without its autograd graph."""
        return MixedHistory(
            self.fraction.detach(), self.ref_value.detach(), self.qr.detach()
        )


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

    def evaluate_update(
        self, field: CellField, patch: PatchFaces, inputs: BoundaryInputs
    ) -> tuple[Evaluation, MixedHistory | None]:
        """Return coefficients and any history for the corrected field."""
        return self.evaluate_with(field, patch, inputs), None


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
        raise ValueError(f"{condition.type} requires {name}")
    return value


class IWallCellFunction(ABC):
    """A wall function that fixes the value of every wall-adjacent cell.

    The cell value is the wall law read at the centroid
    ``y_c = (y1 + y2)/2`` of the fluid part of the cell's wall-normal
    extent ``[y1, y2]`` (see
    :func:`~gridfoam.boundary.conditions.wall.wall_extent`), weighted by
    ``|Sf| c (y2 - y1)`` over the cell's wall faces; see
    :func:`~gridfoam.boundary.conditions.wall.wall_cell_values`. On a
    domain wall ``y_c`` is the cell center, as in OpenFOAM. On a cut cell
    ``y_c >= h/4`` however close the center lies to the wall, so the value
    stays finite and varies continuously with the cut. A layer mean is not
    used: ``epsilon`` and ``omega`` grow like ``1/y``, so the mean over a
    cell much taller than the log layer is dominated by the wall and is
    carried downstream by the flow.

    The transport model pins those cells and replaces their production
    with the wall-shear work read at the same ``y_c``.
    """

    @abstractmethod
    def face_layer(
        self, patch: PatchFaces, *, nu: CellField, k: CellField
    ) -> WallLayer:
        """Near-wall layer of each face of ``patch``.

        Parameters
        ----------
        patch : PatchFaces
            Wall faces.
        nu : CellField
            Molecular kinematic viscosity.
        k : CellField
            Turbulent kinetic energy.

        Returns
        -------
        WallLayer
            Velocity scale, centroid distance and weight per face.
        """

    @abstractmethod
    def face_integral(
        self, patch: PatchFaces, *, nu: CellField, k: CellField
    ) -> tuple[Tensor, Tensor]:
        """Weighted wall-cell value of each face, and its weight.

        Dividing the summed values by the summed weights of a cell gives
        the cell value.

        Parameters
        ----------
        patch : PatchFaces
            Wall faces.
        nu : CellField
            Molecular kinematic viscosity.
        k : CellField
            Turbulent kinetic energy.

        Returns
        -------
        tuple of Tensor
            Value times :attr:`WallLayer.weight`, and the weight, ``[Fp]``.
        """

    @abstractmethod
    def log_gradient(self, layer: WallLayer) -> Tensor:
        """Log-law velocity gradient per unit friction, at the centroid.

        Multiplied by the wall shear stress, this is the production that
        replaces the strain production in the wall cell. It is zero when
        the centroid lies in the viscous sublayer.

        Parameters
        ----------
        layer : WallLayer
            Layer of each face from :meth:`face_layer`.

        Returns
        -------
        Tensor
            ``u_k / (kappa y_c)`` per face, zero inside the sublayer.
        """
