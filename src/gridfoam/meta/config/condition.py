"""Validated field initialization and patch boundary-condition settings."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Literal

from phlower_tensor import PhlowerDimensionTensor
from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)

from gridfoam.meta.config.base import TensorValue
from gridfoam.meta.config.patch_name import PatchEntry
from gridfoam.meta.enums import (
    BoundaryConditionType,
    ExternalWallHeatFluxMode,
)
from gridfoam.utils.dimensions import to_dimensions

type _Fraction = Annotated[float, Field(ge=0, le=1)]


class _BoundaryPatches(BaseModel, frozen=True, extra="forbid"):
    """Patch list shared by every boundary-condition variant.

    Each entry is an exact mesh label, a ``RegexPatch`` from a
    ``re:`` pattern (``re.fullmatch`` against mesh labels), or a
    ``DomainBoundaryPatch`` such as
    ``domain:xMinus``.  Expressions are expanded when the field is
    built.  Mesh labels that start with ``re:`` or ``domain:`` are
    rejected.
    """

    patches: list[PatchEntry]


class BareBoundaryConfig(_BoundaryPatches, frozen=True):
    """Boundary conditions that need only ``type`` and ``patches``."""

    type: Literal[
        BoundaryConditionType.ZERO_GRADIENT,
        BoundaryConditionType.EMPTY,
        BoundaryConditionType.SLIP,
        BoundaryConditionType.NO_SLIP,
        BoundaryConditionType.FIXED_FLUX_PRESSURE,
        BoundaryConditionType.KQR_WALL_FUNCTION,
    ]


class ValueBoundaryConfig(_BoundaryPatches, frozen=True):
    """Boundary conditions that require a prescribed ``value``."""

    type: Literal[
        BoundaryConditionType.FIXED_VALUE,
        BoundaryConditionType.FIXED_GRADIENT,
        BoundaryConditionType.CALCULATED,
        BoundaryConditionType.INLET_OUTLET,
    ]
    value: TensorValue


class OptionalValueBoundaryConfig(_BoundaryPatches, frozen=True):
    """Velocity that follows the pressure-driven inflow / outflow.

    On inflow, ``value`` specifies the tangential velocity. The normal
    component comes from the adjacent cell. The flux selects inflow faces.
    """

    type: Literal[BoundaryConditionType.PRESSURE_INLET_OUTLET_VELOCITY]
    value: TensorValue | None = None


class TotalPressureBoundaryConfig(_BoundaryPatches, frozen=True):
    """Static pressure derived from a prescribed total pressure."""

    type: Literal[BoundaryConditionType.TOTAL_PRESSURE]
    value: TensorValue
    gamma: float = Field(default=1.0, gt=0)


class NutKWallFunctionConfig(_BoundaryPatches, frozen=True):
    """Wall eddy viscosity from the cell-averaged log law and wall ``k``."""

    type: Literal[BoundaryConditionType.NUT_K_WALL_FUNCTION]
    Cmu: float = 0.09
    kappa: float = 0.41
    E: float = 9.8


class EpsilonWallFunctionConfig(_BoundaryPatches, frozen=True):
    """Wall-cell ``epsilon`` and ``k`` production from the near-wall layer.

    Both are cell averages over the wall faces of each cell; ``E`` sets
    the viscous sublayer thickness.
    """

    type: Literal[BoundaryConditionType.EPSILON_WALL_FUNCTION]
    Cmu: float = 0.09
    kappa: float = 0.41
    E: float = 9.8


class OmegaWallFunctionConfig(_BoundaryPatches, frozen=True):
    """Wall-cell ``omega`` and ``k`` production from the near-wall layer.

    Both are cell averages over the wall faces of each cell; ``E`` sets
    the viscous sublayer thickness.
    """

    type: Literal[BoundaryConditionType.OMEGA_WALL_FUNCTION]
    Cmu: float = 0.09
    kappa: float = 0.41
    E: float = 9.8


class NutUSpaldingWallFunctionConfig(_BoundaryPatches, frozen=True):
    """Wall eddy viscosity from Spalding's law fitted to wall shear."""

    type: Literal[BoundaryConditionType.NUT_U_SPALDING_WALL_FUNCTION]
    kappa: float = 0.41
    E: float = 9.8


class AlphatWallFunctionConfig(_BoundaryPatches, frozen=True):
    """Wall turbulent thermal diffusivity from the thermal log law."""

    type: Literal[BoundaryConditionType.ALPHAT_WALL_FUNCTION]
    Cmu: float = 0.09
    kappa: float = 0.41
    E: float = 9.8
    Pr: float = 0.7
    Prt: float = 0.85


class ExternalWallHeatFluxTemperatureConfig(
    _BoundaryPatches, frozen=True, validate_by_alias=True
):
    """Wall temperature from power, heat flux, or an HTC / ambient pair."""

    type: Literal[BoundaryConditionType.EXTERNAL_WALL_HEAT_FLUX_TEMPERATURE]
    mode: ExternalWallHeatFluxMode
    Q: float | None = None
    q: float | None = None
    h: float | None = None
    Ta: float | None = None
    emissivity: _Fraction = 0.0
    thickness_layers: list[float] = Field(
        default_factory=list, alias="thicknessLayers"
    )
    kappa_layers: list[float] = Field(default_factory=list, alias="kappaLayers")
    relaxation: _Fraction = 1.0
    qr_relaxation: _Fraction = Field(default=1.0, alias="qrRelaxation")

    @model_validator(mode="after")
    def _require_mode_fields(self) -> ExternalWallHeatFluxTemperatureConfig:
        validate_wall_heat_flux(
            self.mode,
            Q=self.Q,
            q=self.q,
            h=self.h,
            Ta=self.Ta,
            thickness_layers=self.thickness_layers,
            kappa_layers=self.kappa_layers,
        )
        return self


def validate_wall_heat_flux(
    mode: ExternalWallHeatFluxMode,
    *,
    Q: float | None,
    q: float | None,
    h: float | None,
    Ta: float | None,
    thickness_layers: Sequence[float],
    kappa_layers: Sequence[float],
) -> None:
    """Check mode inputs and paired layers for both construction paths."""
    match mode:
        case ExternalWallHeatFluxMode.POWER:
            if Q is None:
                raise ValueError("power mode requires Q")
        case ExternalWallHeatFluxMode.FLUX:
            if q is None:
                raise ValueError("flux mode requires q")
        case ExternalWallHeatFluxMode.COEFFICIENT:
            if h is None or Ta is None:
                raise ValueError("coefficient mode requires h and Ta")
    if len(thickness_layers) != len(kappa_layers):
        raise ValueError(
            "thicknessLayers and kappaLayers must have the same length"
        )


class MarshakRadiationConfig(_BoundaryPatches, frozen=True):
    """Marshak boundary for the P1 incident-radiation equation."""

    type: Literal[BoundaryConditionType.MARSHAK_RADIATION]
    emissivity: _Fraction = 1.0


type BoundaryConditionConfig = Annotated[
    BareBoundaryConfig
    | ValueBoundaryConfig
    | OptionalValueBoundaryConfig
    | TotalPressureBoundaryConfig
    | NutKWallFunctionConfig
    | EpsilonWallFunctionConfig
    | OmegaWallFunctionConfig
    | NutUSpaldingWallFunctionConfig
    | AlphatWallFunctionConfig
    | ExternalWallHeatFluxTemperatureConfig
    | MarshakRadiationConfig,
    Field(discriminator="type"),
]


class ConditionConfig(BaseModel, frozen=True, arbitrary_types_allowed=True):
    """Initialize a field and select whether to save it.

    Attributes
    ----------
    internal : TensorValue
        Initial value in the cells, in the field's physical units.
    boundary : dict of str to BoundaryConditionConfig
        Patch conditions keyed by patch name.
    export : bool
        Set to ``False`` to exclude this field from snapshots even when
        it appears in ``export_field_names``.
    dimension : PhlowerDimensionTensor
        Required SI exponents in the order mass, length, time,
        temperature, amount of substance, current and luminous intensity.
        Supply seven numbers, a bracketed string such as ``[0 1 -1 0 0 0 0]``
        for velocity, or a map keyed by ``M L T Theta N I J``. Use seven
        zeros for a dimensionless field.
    """

    internal: TensorValue
    boundary: dict[str, BoundaryConditionConfig] = Field(default_factory=dict)
    export: bool = True
    dimension: PhlowerDimensionTensor

    @field_validator("dimension", mode="before")
    @classmethod
    def _dimension_set(cls, value: object) -> PhlowerDimensionTensor:
        return to_dimensions(value)
