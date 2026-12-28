"""Temperature and radiative boundary conditions for heat transport."""

from dataclasses import dataclass
from typing import ClassVar, final, override

import torch
from torch import Tensor

from gridfoam.boundary.conditions.helpers import (
    axial_gradient,
    patch_fraction,
    wall_normal_distance,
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
from gridfoam.meta.config.condition import validate_wall_heat_flux
from gridfoam.meta.enums import (
    BoundaryConditionType,
    ExternalWallHeatFluxMode,
)
from gridfoam.utils.constants import STEFAN_BOLTZMANN
from gridfoam.utils.safe import small_like


def _check_fraction(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between zero and one")


@final
@dataclass(frozen=True)
class ExternalWallHeatFluxTemperatureBC(CoupledBoundaryCondition):
    """Set wall temperature from a heat input or an ambient temperature.

    Supply ``Q`` for total power, ``q`` for a heat flux, or both ``h``
    and ``Ta`` for heat exchange with the surroundings. The last option
    can include solid layers and ambient radiation.

    Attributes
    ----------
    mode : ExternalWallHeatFluxMode
        Selects ``power``, ``flux`` or ``coefficient``.
    Q : float or None
        Total power in watts, distributed over the patch side's wall area.
    q : float or None
        Prescribed heat flux in W/m².
    h : float or None
        Heat transfer coefficient in W/(m² K).
    Ta : float or None
        Ambient temperature in kelvin.
    emissivity : float
        Wall emissivity for ambient radiation in ``coefficient`` mode.
        Zero disables this contribution.
    thickness_layers : tuple of float
        Thickness of each solid layer in metres.
    kappa_layers : tuple of float
        Conductivity of each layer in W/(m K), in thickness order.
    relaxation : float
        Weight of the mixed condition in ``coefficient`` mode. Reducing
        it from one moves the condition toward zero gradient.
    qr_relaxation : float
        Multiplier applied to the supplied radiative flux ``qr``.

    Notes
    -----
    The temperature equation uses ``kappa = nu/Pr + alphat``. Pass the
    volumetric heat capacity ``rho_cp_ref`` at evaluation to convert
    physical heat inputs to kinematic units. The default of one leaves
    their numerical values unchanged.
    """

    mode: ExternalWallHeatFluxMode
    Q: float | None = None
    q: float | None = None
    h: float | None = None
    Ta: float | None = None
    emissivity: float = 0.0
    thickness_layers: tuple[float, ...] = ()
    kappa_layers: tuple[float, ...] = ()
    relaxation: float = 1.0
    qr_relaxation: float = 1.0
    type: ClassVar[BoundaryConditionType] = (
        BoundaryConditionType.EXTERNAL_WALL_HEAT_FLUX_TEMPERATURE
    )
    fixes_value: ClassVar[bool] = False
    assignable: ClassVar[bool] = False

    def __post_init__(self) -> None:
        _check_fraction("emissivity", self.emissivity)
        _check_fraction("relaxation", self.relaxation)
        _check_fraction("qrRelaxation", self.qr_relaxation)
        validate_wall_heat_flux(
            self.mode,
            Q=self.Q,
            q=self.q,
            h=self.h,
            Ta=self.Ta,
            thickness_layers=self.thickness_layers,
            kappa_layers=self.kappa_layers,
        )

    @override
    def evaluate_with(
        self, field: CellField, patch: PatchFaces, inputs: BoundaryInputs
    ) -> Evaluation:
        """Evaluate from the shared coupling inputs; see :meth:`evaluate`."""
        return self.evaluate(
            field,
            patch,
            nu=require_input(self, inputs.nu, "nu"),
            pr=require_input(self, inputs.pr, "Pr"),
            alphat=inputs.alphat,
            nut=inputs.nut,
            prt=inputs.prt,
            qr=inputs.qr,
            rho_cp_ref=1.0 if inputs.rho_cp_ref is None else inputs.rho_cp_ref,
        )

    def evaluate(
        self,
        field: CellField,
        patch: PatchFaces,
        *,
        nu: CellField,
        pr: float | Tensor,
        alphat: CellField | None = None,
        nut: CellField | None = None,
        prt: float | Tensor | None = None,
        qr: FaceField | CellField | None = None,
        rho_cp_ref: float | Tensor = 1.0,
    ) -> Evaluation:
        """Return mixed coefficients for the wall heat condition.

        Parameters
        ----------
        field : CellField
            Scalar temperature being corrected.
        patch : PatchFaces
            Wall side to evaluate.
        nu : CellField
            Molecular kinematic viscosity.
        pr : float or Tensor
            Molecular Prandtl number.
        alphat : CellField or None, optional
            Turbulent thermal diffusivity.
        nut : CellField or None, optional
            Turbulent viscosity used when ``alphat`` is absent.
        prt : float or Tensor or None, optional
            Turbulent Prandtl number used with ``nut``.
        qr : FaceField or CellField or None, optional
            Radiative wall flux.
        rho_cp_ref : float or Tensor, optional
            ``rho*Cp`` converting physical heat data, one when omitted.

        Returns
        -------
        Evaluation
            Value fraction, reference value and reference gradient.

        Raises
        ------
        ValueError
            ``field`` is not scalar, ``nu`` is not scalar, or ``pr`` is
            not positive.
        """
        if not field.is_scalar:
            raise ValueError(
                "externalWallHeatFluxTemperature requires a scalar field"
            )
        kappa = _wall_kappa(patch, nu, pr, alphat=alphat, nut=nut, prt=prt)
        # Wall-normal distance: on a cut face the heat flux crosses the
        # wall, not the background face.
        delta = 1.0 / wall_normal_distance(patch)
        face_t = _face_temperature(field, patch)
        rho_cp = rho_cp_ref
        q_tot = _radiative_flux(patch, qr, self.qr_relaxation) / rho_cp
        if self.mode is ExternalWallHeatFluxMode.POWER:
            assert self.Q is not None
            # Wall area: cut faces project onto it with |n . e_axis|.
            projected = axial_gradient(patch, patch.mag_Sf)
            area = torch.clamp(projected.sum(), min=small_like(projected))
            q_tot = q_tot + (self.Q / rho_cp) / area
        elif self.mode is ExternalWallHeatFluxMode.FLUX:
            assert self.q is not None
            q_tot = q_tot + self.q / rho_cp
        if self.mode is not ExternalWallHeatFluxMode.COEFFICIENT:
            # Neumann: kappa * dT/dn = q_tot, projected on the face axis.
            ref_g = axial_gradient(
                patch, q_tot / torch.maximum(kappa, small_like(kappa))
            )
            return (
                patch_fraction(field, patch, 0.0),
                face_t,
                ref_g,
            )
        assert self.h is not None and self.Ta is not None
        h_kin = self.h / rho_cp
        resistance = _layer_resistance(self.thickness_layers, self.kappa_layers)
        # 1/h_kin = rhoCp/h: solid resistance uses the same scaling.
        resistance = resistance * rho_cp if resistance > 0.0 else 0.0
        hp = _heat_transfer_coeff(
            h_kin,
            face_t,
            self.Ta,
            self.emissivity,
            resistance,
            rho_cp,
        )
        kappa_delta = kappa * delta
        fraction, ref_v = _coefficient_mixed(
            hp, self.Ta, q_tot, face_t, kappa_delta
        )
        if self.relaxation != 1.0:
            # First evaluation has no previous mixed state; relax toward
            # the adiabatic (zero-gradient) limit.
            relax = float(self.relaxation)
            fraction = relax * fraction
            ref_v = relax * ref_v + (1.0 - relax) * face_t
        return (
            fraction,
            ref_v,
            torch.zeros_like(face_t),
        )


@final
@dataclass(frozen=True)
class MarshakRadiationBC(CoupledBoundaryCondition):
    """Set incident radiation ``G`` from wall temperature and emissivity.

    If the temperature has no boundary values yet, the adjacent cell
    supplies the wall temperature ``T_w``.

    Attributes
    ----------
    emissivity : float
        Zero gives a zero gradient. One represents a black surface.

    Notes
    -----
    The reference value is ``4 sigma T_w^4``. The value fraction is
    ``1 / (1 + gamma deltaCoeffs / Ep)`` with
    ``Ep = emissivity / (2 (2 - emissivity))``.
    """

    emissivity: float = 1.0
    type: ClassVar[BoundaryConditionType] = (
        BoundaryConditionType.MARSHAK_RADIATION
    )
    fixes_value: ClassVar[bool] = False
    assignable: ClassVar[bool] = False

    def __post_init__(self) -> None:
        _check_fraction("emissivity", self.emissivity)

    @override
    def evaluate_with(
        self, field: CellField, patch: PatchFaces, inputs: BoundaryInputs
    ) -> Evaluation:
        """Evaluate from the shared coupling inputs; see :meth:`evaluate`."""
        return self.evaluate(
            field,
            patch,
            temperature=require_input(self, inputs.temperature, "T"),
            gamma_rad=require_input(self, inputs.gamma_rad, "gammaRad"),
            sigma=STEFAN_BOLTZMANN if inputs.sigma is None else inputs.sigma,
        )

    def evaluate(
        self,
        field: CellField,
        patch: PatchFaces,
        *,
        temperature: CellField,
        gamma_rad: CellField,
        sigma: float | Tensor = STEFAN_BOLTZMANN,
    ) -> Evaluation:
        """Return Marshak mixed coefficients on the patch.

        Parameters
        ----------
        field : CellField
            Scalar incident radiation being corrected.
        patch : PatchFaces
            Boundary side to evaluate.
        temperature : CellField
            Scalar temperature; its patch values set the wall emission.
        gamma_rad : CellField
            Scalar ``gammaRad``.
        sigma : float or Tensor, optional
            Stefan-Boltzmann constant, ``STEFAN_BOLTZMANN`` when omitted.

        Returns
        -------
        Evaluation
            Value fraction, reference value and reference gradient.

        Raises
        ------
        ValueError
            ``field``, ``T`` or ``gamma_rad`` is not scalar.
        """
        if not field.is_scalar:
            raise ValueError("MarshakRadiation requires a scalar field")
        if not temperature.is_scalar:
            raise ValueError("MarshakRadiation requires temperature T")
        if not gamma_rad.is_scalar:
            raise ValueError("MarshakRadiation requires gammaRad")
        # The wall radiates at its own temperature, as OpenFOAM reads the
        # patch value of T; a fixed-temperature wall differs from the
        # adjacent cell by O(h), which would make the coupling first order.
        wall_temperature = _face_temperature(temperature, patch)
        gamma = gamma_rad.data[patch.adj_cells]
        delta = 1.0 / wall_normal_distance(patch)
        ep = self.emissivity / (2.0 * (2.0 - self.emissivity))
        ref_v = 4.0 * sigma * torch.pow(wall_temperature, 4)
        fraction = ep / (ep + gamma * delta) if ep else torch.zeros_like(gamma)
        return (
            fraction,
            ref_v,
            torch.zeros_like(wall_temperature),
        )


def _wall_kappa(
    patch: PatchFaces,
    nu: CellField,
    pr: float | Tensor,
    *,
    alphat: CellField | None = None,
    nut: CellField | None = None,
    prt: float | Tensor | None = None,
) -> Tensor:
    """Kinematic wall conductivity ``nu/Pr + alphat``."""
    if not nu.is_scalar:
        raise ValueError(
            "externalWallHeatFluxTemperature requires molecular viscosity"
        )
    if pr <= 0.0:
        raise ValueError(
            "externalWallHeatFluxTemperature requires a positive Pr"
        )
    kappa = nu.data[patch.adj_cells] / pr
    if alphat is not None and alphat.is_scalar:
        kappa = kappa + alphat.data[patch.adj_cells]
    elif nut is not None and nut.is_scalar and prt is not None:
        kappa = kappa + nut.data[patch.adj_cells] / prt
    return torch.clamp(kappa, min=0.0)


def _face_temperature(field: CellField, patch: PatchFaces) -> Tensor:
    """Return face temperature, falling back to the adjacent cell value."""
    boundary = field.boundary
    if boundary is not None and boundary.values is not None:
        return boundary.values.psi.boundary_side(patch.kind, patch.side)[
            patch.idx
        ]
    return field.data[patch.adj_cells]


def _radiative_flux(
    patch: PatchFaces, qr: FaceField | CellField | None, qr_relaxation: float
) -> Tensor:
    """Patch radiative flux ``qr``, or zeros."""
    zeros = patch.mag_d.new_zeros(patch.num_faces)
    if qr is None:
        return zeros
    if isinstance(qr, FaceField):
        values = qr.on_patch(patch)
    elif isinstance(qr, CellField) and qr.is_scalar:
        values = qr.data[patch.adj_cells]
    else:
        return zeros
    return float(qr_relaxation) * values


def _layer_resistance(
    thicknesses: tuple[float, ...], conductivities: tuple[float, ...]
) -> float:
    """Sum of ``L/kappa`` for optional thin solid layers."""
    total = 0.0
    for thickness, conductivity in zip(
        thicknesses, conductivities, strict=True
    ):
        if conductivity > 0.0:
            total += thickness / conductivity
    return total


def _heat_transfer_coeff(
    h: float | Tensor,
    face_t: Tensor,
    ambient: float,
    emissivity: float,
    resistance: float | Tensor,
    rho_cp: float | Tensor,
) -> Tensor:
    """Effective HTC including linearized ambient radiation."""
    convective = torch.ones_like(face_t) * h
    if emissivity > 0.0:
        sigma = STEFAN_BOLTZMANN / rho_cp
        ta = face_t.new_tensor(ambient)
        radiative = (
            emissivity
            * sigma
            * (
                torch.pow(ta, 3)
                + torch.pow(face_t, 3)
                + ta * face_t * (ta + face_t)
            )
        )
        convective = convective + radiative
    if resistance > 0.0:
        safe = torch.clamp(convective, min=small_like(face_t))
        return 1.0 / (1.0 / safe + resistance)
    return convective


def _coefficient_mixed(
    hp: Tensor,
    ambient: float,
    q_tot: Tensor,
    face_t: Tensor,
    kappa_delta: Tensor,
) -> tuple[Tensor, Tensor]:
    """OpenFOAM coefficient-mode ``valueFraction`` and ``refValue``."""
    hp_safe = torch.maximum(hp, small_like(hp))
    ta = face_t.new_tensor(ambient)
    hp_ta = hp_safe * ta
    negative = q_tot < 0.0
    hpm = hp_safe - q_tot / torch.clamp(face_t, min=small_like(face_t))
    hpm = torch.maximum(hpm, small_like(hpm))
    ref_neg = hp_ta / hpm
    frac_neg = hpm / (hpm + kappa_delta)
    ref_pos = (hp_ta + q_tot) / hp_safe
    frac_pos = hp_safe / (hp_safe + kappa_delta)
    ref_v = torch.where(negative, ref_neg, ref_pos)
    fraction = torch.where(negative, frac_neg, frac_pos)
    return fraction, ref_v
