"""Flow and pressure coupling boundary conditions."""

from __future__ import annotations

from typing import ClassVar, final, override

import torch
from torch import Tensor

from gridfoam.boundary.conditions.helpers import (
    patch_fraction,
    patch_value,
    patch_zero,
    ref_for_face,
    unit_area_normal,
    validate_boundary_shape,
)
from gridfoam.boundary.conditions.interfaces import (
    BoundaryInputs,
    CoupledBoundaryCondition,
    Evaluation,
    require_input,
)
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.enums import BoundaryConditionType
from gridfoam.utils.dimensions import dimKinematicPressure, dimPressure


@final
class InletOutletBC(CoupledBoundaryCondition):
    """Prescribe a value on inflow and a zero gradient on outflow.

    Pass the current outward flux ``phi`` on each evaluation. Use a
    zero-gradient condition for initialization before a flux is available.

    Attributes
    ----------
    inlet_value : torch.Tensor
        Value applied to faces where ``phi < 0``.
    """

    type: ClassVar[BoundaryConditionType] = BoundaryConditionType.INLET_OUTLET
    fixes_value: ClassVar[bool] = True
    # mixedFvPatchField::assignable is false; inletOutlet overrides it.
    assignable: ClassVar[bool] = True

    inlet_value: Tensor

    @property
    @override
    def adjustable_outflow(self) -> bool:
        """Only the inflowing part of an inletOutlet patch is prescribed."""
        return True

    @staticmethod
    def inflow(phi: FaceField, patch: PatchFaces) -> Tensor:
        """Select the same faces for prescribed values and pressure gauges."""
        return phi.on_patch(patch) < 0.0

    def __init__(self, inlet_value: Tensor):
        self.inlet_value = inlet_value

    @override
    def evaluate_with(
        self, field: CellField, patch: PatchFaces, inputs: BoundaryInputs
    ) -> Evaluation:
        """Evaluate from the shared coupling inputs; see :meth:`evaluate`."""
        return self.evaluate(
            field, patch, phi=require_input(self, inputs.phi, "phi")
        )

    def evaluate(
        self, field: CellField, patch: PatchFaces, *, phi: FaceField
    ) -> Evaluation:
        """Return inflow Dirichlet and outflow zero-gradient coefficients.

        Parameters
        ----------
        field : CellField
            Field being corrected.
        patch : PatchFaces
            Boundary side to evaluate.
        phi : FaceField
            Face flux. A negative boundary value is inflow.

        Returns
        -------
        Evaluation
            Value fraction, reference value and reference gradient.
        """
        value = self.inlet_value.to(
            dtype=field.data.dtype, device=field.data.device
        )
        validate_boundary_shape(value, field, patch, "inlet value")
        if patch.num_faces == 0:
            return (
                patch_fraction(field, patch, 0.0),
                patch_zero(field, patch),
                patch_zero(field, patch),
            )
        inflow = self.inflow(phi, patch)
        expand = inflow.reshape(-1, *([1] * len(field.component_shape)))
        return (
            inflow.to(dtype=field.data.dtype),
            torch.where(expand, value, patch_zero(field, patch)),
            patch_zero(field, patch),
        )


@final
class PressureInletOutletVelocityBC(CoupledBoundaryCondition):
    """Set the tangential velocity on inflow and copy velocity on outflow.

    The normal component always comes from the adjacent cell. Supply
    the current flux on each evaluation to identify inflow faces.

    Attributes
    ----------
    tangential_velocity : torch.Tensor or None
        Inflow velocity projected onto the patch tangent plane. With
        ``None`` the inflow is normal to the patch.

    Notes
    -----
    OpenFOAM ``pressureInletOutletVelocity`` uses a zero reference
    gradient and ``valueFraction = neg(phi) (I - sqr(n))``. The diagonal
    weight is the square root of the fraction's diagonal.
    """

    type: ClassVar[BoundaryConditionType] = (
        BoundaryConditionType.PRESSURE_INLET_OUTLET_VELOCITY
    )
    fixes_value: ClassVar[bool] = True
    # directionMixed::assignable is false; this condition overrides it.
    assignable: ClassVar[bool] = True

    tangential_velocity: Tensor | None

    def __init__(self, tangential_velocity: Tensor | None = None) -> None:
        self.tangential_velocity = tangential_velocity

    @override
    def evaluate_with(
        self, field: CellField, patch: PatchFaces, inputs: BoundaryInputs
    ) -> Evaluation:
        """Evaluate from the shared coupling inputs; see :meth:`evaluate`."""
        return self.evaluate(
            field, patch, phi=require_input(self, inputs.phi, "phi")
        )

    def evaluate(
        self, field: CellField, patch: PatchFaces, *, phi: FaceField
    ) -> Evaluation:
        """Return direction-mixed coefficients from the flux sign.

        Parameters
        ----------
        field : CellField
            Velocity being corrected.
        patch : PatchFaces
            Boundary side to evaluate.
        phi : FaceField
            Face flux. A negative boundary value is inflow.

        Returns
        -------
        Evaluation
            Value fraction, reference value and reference gradient.
        """
        if field.component_shape != (3,):
            raise ValueError(
                "pressureInletOutletVelocity requires a vector field"
            )
        if patch.num_faces == 0:
            return (
                patch_fraction(field, patch, 0.0),
                patch_zero(field, patch),
                patch_zero(field, patch),
            )
        normal = unit_area_normal(patch.Sf, patch.mag_Sf)
        internal = field.data[patch.adj_cells]
        phi_b = phi.on_patch(patch)
        inflow = (phi_b < 0).to(dtype=field.data.dtype)[..., None]
        diagonal = (1.0 - normal * normal).clamp(min=0)
        fraction = inflow * torch.sqrt(diagonal)
        tangential = _tangential(self.tangential_velocity, field, patch, normal)
        normal_speed = (internal * normal).sum(dim=-1, keepdim=True)
        face = (
            inflow * tangential
            + (1.0 - inflow) * internal
            + inflow * normal * normal_speed
        )
        ref_v, ref_g = ref_for_face(fraction, internal, face, patch.mag_d)
        return fraction, ref_v, ref_g


@final
class TotalPressureBC(CoupledBoundaryCondition):
    """Compute the static pressure needed to maintain total pressure.

    Inflow subtracts the dynamic pressure. Outflow uses ``p0`` directly.
    Supply the flux and evaluated velocity on the patch. For kinematic
    pressure the inflow correction is ``0.5 * |U|^2``. Physical pressure
    also requires density ``rho`` or compressibility ``psi``.

    Attributes
    ----------
    p0 : torch.Tensor
        Prescribed total pressure in the pressure field's units.
    gamma : float
        Heat capacity ratio used with ``psi``. Values at or below one
        select the isothermal relation.
    """

    type: ClassVar[BoundaryConditionType] = BoundaryConditionType.TOTAL_PRESSURE
    fixes_value: ClassVar[bool] = True
    assignable: ClassVar[bool] = False

    p0: Tensor
    gamma: float

    def __init__(self, p0: Tensor, *, gamma: float = 1.0) -> None:
        if gamma <= 0.0:
            raise ValueError("totalPressure gamma must be positive")
        self.p0 = p0
        self.gamma = gamma

    @override
    def evaluate_with(
        self, field: CellField, patch: PatchFaces, inputs: BoundaryInputs
    ) -> Evaluation:
        """Evaluate from the shared coupling inputs; see :meth:`evaluate`."""
        return self.evaluate(
            field,
            patch,
            velocity=require_input(self, inputs.velocity, "U"),
            phi=require_input(self, inputs.phi, "phi"),
            rho=inputs.rho,
            psi=inputs.psi,
        )

    def evaluate(
        self,
        field: CellField,
        patch: PatchFaces,
        *,
        velocity: CellField,
        phi: FaceField,
        rho: CellField | None = None,
        psi: CellField | None = None,
    ) -> Evaluation:
        """Return the static pressure as a fixed face value.

        Parameters
        ----------
        field : CellField
            Pressure being corrected.
        patch : PatchFaces
            Boundary side to evaluate.
        velocity : CellField
            Velocity at the patch.
        phi : FaceField
            Face flux. A negative boundary value is inflow.
        rho : CellField, optional
            Density, required for a pressure dimension.
        psi : CellField, optional
            Compressibility, used with ``gamma`` when ``rho`` is absent.

        Returns
        -------
        Evaluation
            Fixed value fraction, static pressure and a zero gradient.
        """
        if not field.is_scalar:
            raise ValueError("totalPressure requires a scalar field")
        p0 = self.p0.to(dtype=field.data.dtype, device=field.data.device)
        validate_boundary_shape(p0, field, patch, "total pressure")
        if patch.num_faces == 0:
            return (
                patch_fraction(field, patch, 1.0),
                patch_value(field, patch, p0),
                patch_zero(field, patch),
            )
        if velocity.component_shape != (3,):
            raise ValueError("totalPressure velocity must be a vector")
        static = _static_pressure(
            field,
            patch,
            p0,
            self.gamma,
            velocity=velocity,
            phi=phi,
            rho=rho,
            psi=psi,
        )
        return (
            patch_fraction(field, patch, 1.0),
            patch_value(field, patch, static),
            patch_zero(field, patch),
        )


@final
class FixedFluxPressureBC(CoupledBoundaryCondition):
    """Pressure gradient from ``constrainPressure``.

    With the coupling fields present::

        snGrad(p) = (phiHbyA - rho (Sf & U)) / (|Sf| rAtU)

    ``U``, ``rAtU`` and ``rho`` are the evaluated patch values.  ``rho``
    defaults to 1. Supply the coupling fields explicitly. A caller that
    initializes pressure before those fields exist evaluates a zero-gradient
    condition for that initial state.
    """

    type: ClassVar[BoundaryConditionType] = (
        BoundaryConditionType.FIXED_FLUX_PRESSURE
    )

    @override
    def evaluate_with(
        self, field: CellField, patch: PatchFaces, inputs: BoundaryInputs
    ) -> Evaluation:
        """Evaluate from the shared coupling inputs; see :meth:`evaluate`."""
        return self.evaluate(
            field,
            patch,
            phi_hby_a=require_input(self, inputs.phi_hby_a, "phiHbyA"),
            r_at_u=require_input(self, inputs.r_at_u, "rAtU"),
            velocity=require_input(self, inputs.velocity, "U"),
            rho=inputs.rho,
        )

    def evaluate(
        self,
        field: CellField,
        patch: PatchFaces,
        *,
        phi_hby_a: FaceField,
        r_at_u: CellField,
        velocity: CellField,
        rho: CellField | None = None,
    ) -> Evaluation:
        """Return the pressure gradient that matches the predicted flux.

        Parameters
        ----------
        field : CellField
            Pressure being corrected.
        patch : PatchFaces
            Boundary side to evaluate.
        phi_hby_a : FaceField
            Predicted flux before the pressure gradient is applied.
        r_at_u : CellField
            Inverse momentum diagonal, including the SIMPLEC correction.
        velocity : CellField
            Velocity used in the flux constraint.
        rho : CellField, optional
            Density. Defaults to 1.

        Returns
        -------
        Evaluation
            Zero value fraction, zero reference value and ``snGrad(p)``.
        """
        if not field.is_scalar:
            raise ValueError("fixedFluxPressure requires a scalar field")
        if patch.num_faces == 0:
            return (
                patch_fraction(field, patch, 0.0),
                patch_zero(field, patch),
                patch_zero(field, patch),
            )
        if velocity.component_shape != (3,):
            raise ValueError("fixedFluxPressure velocity must be a vector")
        predicted = phi_hby_a.on_patch(patch)
        face_velocity = _patch_values(velocity, patch, "fixedFluxPressure")
        target = (face_velocity * patch.Sf).sum(dim=-1)
        resistance = _patch_values(r_at_u, patch, "fixedFluxPressure")
        density = (
            _patch_values(rho, patch, "fixedFluxPressure")
            if rho is not None
            else 1.0
        )
        ref_g = (predicted - density * target) / (patch.mag_Sf * resistance)
        return (
            patch_fraction(field, patch, 0.0),
            patch_zero(field, patch),
            ref_g,
        )


def _tangential(
    supplied: Tensor | None,
    field: CellField,
    patch: PatchFaces,
    normal: Tensor,
) -> Tensor:
    """Return the reference velocity with its normal component removed."""
    if supplied is None:
        return torch.zeros_like(normal)
    value = supplied.to(dtype=normal.dtype, device=normal.device)
    validate_boundary_shape(value, field, patch, "tangential velocity")
    speed = (value * normal).sum(dim=-1, keepdim=True)
    return value - speed * normal


def _static_pressure(
    field: CellField,
    patch: PatchFaces,
    p0: Tensor,
    gamma: float,
    *,
    velocity: CellField,
    phi: FaceField,
    rho: CellField | None,
    psi: CellField | None,
) -> Tensor:
    """Compute static pressure from total pressure and the local dynamic head.

    Subtracts the inflow dynamic contribution from ``p0``
    (OpenFOAM ``totalPressureFvPatchScalarField::updateCoeffs``).
    """
    face_velocity = _patch_values(velocity, patch, "totalPressure")
    speed_sq = (face_velocity * face_velocity).sum(dim=-1)
    phi_b = phi.on_patch(patch)
    half_dynamic = 0.5 * (phi_b < 0).to(speed_sq.dtype) * speed_sq
    dimension = field.dimension
    if dimension == dimKinematicPressure:
        return p0 - half_dynamic
    if dimension != dimPressure:
        raise ValueError(
            f"totalPressure on {field.name!r} needs kinematic or static"
            + " pressure dimensions"
        )
    if psi is not None:
        if not psi.is_scalar:
            raise ValueError("totalPressure psi must be a scalar")
        compressibility = _patch_values(psi, patch, "totalPressure")
        if gamma > 1.0:
            g_m1_by_g = (gamma - 1.0) / gamma
            return p0 / torch.pow(
                1.0 + compressibility * g_m1_by_g * half_dynamic,
                1.0 / g_m1_by_g,
            )
        return p0 / (1.0 + compressibility * half_dynamic)
    if rho is None:
        raise ValueError(
            f"totalPressure on {field.name!r} with pressure dimensions"
            + " needs rho or psi"
        )
    if not rho.is_scalar:
        raise ValueError("totalPressure density must be a scalar")
    return p0 - _patch_values(rho, patch, "totalPressure") * half_dynamic


def _patch_values(
    field: CellField, patch: PatchFaces, condition: str
) -> Tensor:
    """Return evaluated patch face values."""
    if field.boundary is None or field.boundary.values is None:
        raise ValueError(
            f"{condition} needs the boundary of {field.name!r} evaluated"
        )
    return field.boundary.values.psi.boundary_side(patch.kind, patch.side)[
        patch.idx
    ]
