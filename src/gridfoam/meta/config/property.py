"""Material coefficients and flow, turbulence and heat-model settings."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, ClassVar, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    model_serializer,
    model_validator,
)

from gridfoam.meta.config.base import Float3, NotBindable, OpenFoamModel
from gridfoam.meta.enums import (
    LaminarModelType,
    LESModelType,
    RadiationModelType,
    RASModelType,
    StrainFunctionType,
    TransportModelType,
    TurbulenceType,
)


# ---------------------------------------------------------------------------
# TransportProperties configuration
# ---------------------------------------------------------------------------
class NewtonianCoeffs(OpenFoamModel, frozen=True):
    """Coefficients of a constant kinematic viscosity."""

    needs_rate: ClassVar[bool] = False
    nu: float = Field(gt=0, allow_inf_nan=False)


class NewtonianTransportConfig(NewtonianCoeffs, frozen=True):
    """Constant kinematic viscosity. ``nu`` is read from the top dictionary."""

    type: Literal[TransportModelType.NEWTONIAN]


class BirdCarreauCoeffs(OpenFoamModel, frozen=True):
    """Coefficients of the Bird–Carreau viscosity law."""

    needs_rate: ClassVar[bool] = True
    nu0: float
    nu_inf: float = Field(alias="nuInf")
    k: float
    n: float
    a: float = 2.0


class BirdCarreauTransportConfig(BirdCarreauCoeffs, frozen=True):
    """Bird-Carreau viscosity from ``BirdCarreauCoeffs``."""

    type: Literal[TransportModelType.BIRD_CARREAU]


class CrossPowerLawCoeffs(OpenFoamModel, frozen=True):
    """Coefficients of the Cross power-law viscosity."""

    needs_rate: ClassVar[bool] = True
    nu0: float
    nu_inf: float = Field(alias="nuInf")
    m: float
    n: float


class CrossPowerLawTransportConfig(CrossPowerLawCoeffs, frozen=True):
    """Cross-power-law viscosity from ``CrossPowerLawCoeffs``."""

    type: Literal[TransportModelType.CROSS_POWER_LAW]


def _check_viscosity_bounds(minimum: float, maximum: float) -> None:
    if minimum > maximum:
        raise ValueError("nuMin must be less than or equal to nuMax")


class PowerLawTransportConfig(OpenFoamModel, frozen=True):
    """Power-law viscosity from ``powerLawCoeffs``.

    The result is clipped to ``nuMin`` and ``nuMax``. ``nuMin`` must
    not exceed ``nuMax``.
    """

    needs_rate: ClassVar[bool] = True
    type: Literal[TransportModelType.POWER_LAW]
    k: float
    n: float
    nu_min: Annotated[float, NotBindable()] = Field(alias="nuMin")
    nu_max: Annotated[float, NotBindable()] = Field(alias="nuMax")

    @model_validator(mode="after")
    def _nu_min_not_above_nu_max(self) -> PowerLawTransportConfig:
        _check_viscosity_bounds(self.nu_min, self.nu_max)
        return self


class HerschelBulkleyCoeffs(OpenFoamModel, frozen=True):
    """Coefficients of the Herschel–Bulkley viscosity."""

    needs_rate: ClassVar[bool] = True
    k: float
    n: float
    tau0: float
    nu0: float


class HerschelBulkleyTransportConfig(HerschelBulkleyCoeffs, frozen=True):
    """Herschel-Bulkley viscosity from ``HerschelBulkleyCoeffs``."""

    type: Literal[TransportModelType.HERSCHEL_BULKLEY]


class CassonCoeffs(OpenFoamModel, frozen=True):
    """Coefficients of the Casson viscosity."""

    needs_rate: ClassVar[bool] = True
    m: float
    tau0: float
    nu_min: Annotated[float, NotBindable()] = Field(alias="nuMin")
    nu_max: Annotated[float, NotBindable()] = Field(alias="nuMax")

    @model_validator(mode="after")
    def _nu_min_not_above_nu_max(self) -> CassonCoeffs:
        _check_viscosity_bounds(self.nu_min, self.nu_max)
        return self


class CassonTransportConfig(CassonCoeffs, frozen=True):
    """Casson viscosity from ``CassonCoeffs``.

    The result is clipped to ``nuMin`` and ``nuMax``. ``nuMin`` must
    not exceed ``nuMax``.
    """

    type: Literal[TransportModelType.CASSON]


class ConstantStrainFunction(OpenFoamModel, frozen=True):
    """Strain-rate function that returns a fixed viscosity."""

    needs_rate: ClassVar[bool] = False
    type: Literal[StrainFunctionType.CONSTANT]
    value: float


class PolynomialStrainFunction(OpenFoamModel, frozen=True):
    """Strain-rate function ``sum(coefficient * rate**exponent)``.

    Each pair is ``(coefficient, exponent)``.
    """

    needs_rate: ClassVar[bool] = True
    type: Literal[StrainFunctionType.POLYNOMIAL]
    coeffs: list[tuple[float, float]]


type StrainFunction = Annotated[
    ConstantStrainFunction | PolynomialStrainFunction,
    Field(discriminator="type"),
]


class StrainRateFunctionTransportConfig(OpenFoamModel, frozen=True):
    """Viscosity from ``strainRateFunctionCoeffs`` ``function``."""

    type: Literal[TransportModelType.STRAIN_RATE_FUNCTION]
    function: StrainFunction

    @property
    def needs_rate(self) -> bool:
        """Whether ``function`` depends on the strain rate."""
        return self.function.needs_rate


class ArrheniusFactor(OpenFoamModel, frozen=True):
    """Coefficients of the factor ``exp(-alpha*(field - Talpha))``."""

    alpha: float
    t_alpha: float = Field(alias="Talpha")
    field: str = "T"


type ArrheniusBase = (
    NewtonianCoeffs
    | BirdCarreauCoeffs
    | CrossPowerLawCoeffs
    | HerschelBulkleyCoeffs
    | CassonCoeffs
)

_ARRHENIUS_BASES: dict[TransportModelType, type[ArrheniusBase]] = {
    TransportModelType.ARRHENIUS_NEWTONIAN: NewtonianCoeffs,
    TransportModelType.ARRHENIUS_BIRD_CARREAU: BirdCarreauCoeffs,
    TransportModelType.ARRHENIUS_CROSS_POWER_LAW: CrossPowerLawCoeffs,
    TransportModelType.ARRHENIUS_HERSCHEL_BULKLEY: HerschelBulkleyCoeffs,
    TransportModelType.ARRHENIUS_CASSON: CassonCoeffs,
}
_ARRHENIUS_KEYS = frozenset({"alpha", "Talpha", "t_alpha", "field"})


class ArrheniusTransportConfig(OpenFoamModel, frozen=True):
    """A base viscosity law times the Arrhenius factor.

    The case file keeps OpenFOAM's flat form: ``type`` such as
    ``ArrheniusNewtonian``, the coefficients of the base law and
    ``alpha``, ``Talpha`` and ``field`` side by side. ``type`` selects
    the class of ``base``.
    """

    type: Literal[
        TransportModelType.ARRHENIUS_NEWTONIAN,
        TransportModelType.ARRHENIUS_BIRD_CARREAU,
        TransportModelType.ARRHENIUS_CROSS_POWER_LAW,
        TransportModelType.ARRHENIUS_HERSCHEL_BULKLEY,
        TransportModelType.ARRHENIUS_CASSON,
    ]
    base: ArrheniusBase
    arrhenius: ArrheniusFactor

    @model_validator(mode="before")
    @classmethod
    def _split_flat_entry(cls, data: object) -> object:
        if not isinstance(data, dict) or "type" not in data:
            return data
        entry: dict[str, object] = dict(data)
        base_class = _ARRHENIUS_BASES[TransportModelType(entry["type"])]
        if "base" in entry:
            base = entry["base"]
            arrhenius = entry.get("arrhenius")
        else:
            base = {
                key: value
                for key, value in entry.items()
                if key != "type" and key not in _ARRHENIUS_KEYS
            }
            arrhenius = {
                key: value
                for key, value in entry.items()
                if key in _ARRHENIUS_KEYS
            }
        if not isinstance(base, base_class):
            base = base_class.model_validate(base)
        return {"type": entry["type"], "base": base, "arrhenius": arrhenius}

    @model_serializer(mode="wrap")
    def _flatten(self, handler: Callable[[object], object]) -> object:
        data = handler(self)
        if not isinstance(data, dict):
            return data
        nested: dict[str, object] = data
        base = nested.pop("base")
        arrhenius = nested.pop("arrhenius")
        assert isinstance(base, dict) and isinstance(arrhenius, dict)
        return {**nested, **base, **arrhenius}

    @property
    def needs_rate(self) -> bool:
        """Whether the base law depends on the strain rate."""
        return self.base.needs_rate

    @property
    def rescales_stored(self) -> bool:
        """Whether the factor multiplies the stored viscosity again.

        OpenFOAM ``Arrhenius<Newtonian>::correct`` does not rebuild the
        base viscosity, so each call multiplies the previous value.
        """
        return isinstance(self.base, NewtonianCoeffs)


type TransportConfig = Annotated[
    NewtonianTransportConfig
    | BirdCarreauTransportConfig
    | CrossPowerLawTransportConfig
    | PowerLawTransportConfig
    | HerschelBulkleyTransportConfig
    | CassonTransportConfig
    | StrainRateFunctionTransportConfig
    | ArrheniusTransportConfig,
    Field(discriminator="type"),
]


type GeneralizedViscosity = Annotated[
    BirdCarreauTransportConfig
    | CrossPowerLawTransportConfig
    | PowerLawTransportConfig
    | HerschelBulkleyTransportConfig
    | CassonTransportConfig
    | StrainRateFunctionTransportConfig,
    Field(discriminator="type"),
]

# ---------------------------------------------------------------------------
# TurbulenceProperties configuration
# ---------------------------------------------------------------------------
_LES_CE = 1.048


class LaminarTurbulence(OpenFoamModel, frozen=True):
    """Laminar simulation. No turbulence transport is solved."""

    type: Literal[TurbulenceType.LAMINAR] = Field(
        default=TurbulenceType.LAMINAR, alias="simulationType"
    )


class _RASTurbulence(OpenFoamModel, frozen=True):
    type: Literal[TurbulenceType.RAS] = Field(
        default=TurbulenceType.RAS, alias="simulationType"
    )
    turbulence: bool = True
    k_min: Annotated[float, NotBindable()] = Field(default=1e-15, alias="kMin")
    epsilon_min: Annotated[float, NotBindable()] = Field(
        default=1e-15, alias="epsilonMin"
    )


class _LESTurbulence(OpenFoamModel, frozen=True):
    type: Literal[TurbulenceType.LES] = Field(
        default=TurbulenceType.LES, alias="simulationType"
    )
    turbulence: bool = True
    ce: float = Field(default=_LES_CE, alias="Ce")


# ---------------------------------------------------------------------------
# nut = 0
# ---------------------------------------------------------------------------
class StokesTurbulence(LaminarTurbulence, frozen=True):
    """Stokes flow. Turbulent viscosity is zero."""

    model: Literal[LaminarModelType.STOKES] = LaminarModelType.STOKES


class GeneralizedNewtonianTurbulence(LaminarTurbulence, frozen=True):
    """Laminar viscosity from a generalized Newtonian model."""

    model: Literal[LaminarModelType.GENERALIZED_NEWTONIAN] = (
        LaminarModelType.GENERALIZED_NEWTONIAN
    )
    viscosity: GeneralizedViscosity


# ---------------------------------------------------------------------------
# nut = Cmu k^2/epsilon
# ---------------------------------------------------------------------------
class _CmuKEpsilon(_RASTurbulence, frozen=True):
    """RAS closure whose eddy viscosity is ``Cmu k^2 / epsilon``."""

    Cmu: float = 0.09


class KEpsilonTurbulence(_CmuKEpsilon, frozen=True):
    """Standard ``k–epsilon`` RAS model."""

    model: Literal[RASModelType.K_EPSILON] = RASModelType.K_EPSILON
    C1: float = 1.44
    C2: float = 1.92
    C3: float = 0.0
    sigmak: float = 1.0
    sigma_eps: float = Field(default=1.3, alias="sigmaEps")


# ---------------------------------------------------------------------------
# nut = Cmu(grad(U)) k^2/epsilon
# ---------------------------------------------------------------------------
class RealizableKETurbulence(_RASTurbulence, frozen=True):
    """Realizable ``k–epsilon`` RAS model."""

    model: Literal[RASModelType.REALIZABLE_KE] = RASModelType.REALIZABLE_KE
    A0: float = 4.0
    C2: float = 1.9
    sigmak: float = 1.0
    sigma_eps: float = Field(default=1.2, alias="sigmaEps")


# ---------------------------------------------------------------------------
# nut = a1 k / max(a1 omega, b1 F2 S)
# ---------------------------------------------------------------------------
class KOmegaSSTTurbulence(_RASTurbulence, frozen=True):
    """Menter ``k–omega`` SST RAS model (OpenFOAM ``kOmegaSST``)."""

    model: Literal[RASModelType.K_OMEGA_SST] = RASModelType.K_OMEGA_SST
    alpha_k1: float = Field(default=0.85, alias="alphaK1")
    alpha_k2: float = Field(default=1.0, alias="alphaK2")
    alpha_omega1: float = Field(default=0.5, alias="alphaOmega1")
    alpha_omega2: float = Field(default=0.856, alias="alphaOmega2")
    gamma1: float = 5.0 / 9.0
    gamma2: float = 0.44
    beta1: float = 0.075
    beta2: float = 0.0828
    beta_star: float = Field(default=0.09, alias="betaStar")
    a1: float = 0.31
    b1: float = 1.0
    c1: float = 10.0
    f3: bool = Field(default=False, alias="F3")
    omega_min: Annotated[float, NotBindable()] = Field(
        default=1e-15, alias="omegaMin"
    )


# ---------------------------------------------------------------------------
# nut = nuTilda fv1
# ---------------------------------------------------------------------------
class _SATurbulence(_RASTurbulence, frozen=True):
    """Spalart–Allmaras closure with ``nut = nuTilda * fv1``."""

    Cv1: float = 7.1


class SpalartAllmarasTurbulence(_SATurbulence, frozen=True):
    """Spalart–Allmaras one-equation RAS model."""

    model: Literal[RASModelType.SPALART_ALLMARAS] = (
        RASModelType.SPALART_ALLMARAS
    )
    sigma_nut: float = Field(default=0.66666, alias="sigmaNut")
    kappa: float = 0.41
    Cb1: float = 0.1355
    Cb2: float = 0.622
    Cw2: float = 0.3
    Cw3: float = 2.0
    Cs: float = 0.3
    ft2: bool = False
    Ct3: Annotated[float, NotBindable()] = 1.2
    Ct4: Annotated[float, NotBindable()] = 0.5


# ---------------------------------------------------------------------------
# Algebraic sub-grid viscosity from grad(U) and delta
# ---------------------------------------------------------------------------
class _CkDelta(_LESTurbulence, frozen=True):
    """LES closure whose eddy viscosity is ``Ck * delta * sqrt(k)``."""

    ck: float = Field(default=0.094, alias="Ck")


class SmagorinskyTurbulence(_CkDelta, frozen=True):
    """Smagorinsky LES with equilibrium subgrid kinetic energy."""

    model: Literal[LESModelType.SMAGORINSKY] = LESModelType.SMAGORINSKY


class WALETurbulence(_CkDelta, frozen=True):
    """WALE LES model with equilibrium subgrid kinetic energy."""

    model: Literal[LESModelType.WALE] = LESModelType.WALE
    Cw: float = 0.325
    ce: Annotated[float, NotBindable()] = Field(default=_LES_CE, alias="Ce")


class SigmaTurbulence(_LESTurbulence, frozen=True):
    """Sigma LES model."""

    model: Literal[LESModelType.SIGMA] = LESModelType.SIGMA
    Csigma: float = 1.68
    ce: Annotated[float, NotBindable()] = Field(default=_LES_CE, alias="Ce")


def _default_turbulence_model(value: object) -> object:
    if not isinstance(value, dict) or "model" in value:
        return value
    data: dict[str, object] = {}
    for key, item in value.items():
        if isinstance(key, str):
            data[key] = item
    kind = data.get("type", data.get("simulationType", "laminar"))
    if kind == TurbulenceType.LAMINAR or kind == "laminar":
        data["model"] = LaminarModelType.STOKES
        return data
    return value


type TurbulenceConfig = Annotated[
    StokesTurbulence
    | GeneralizedNewtonianTurbulence
    | KEpsilonTurbulence
    | RealizableKETurbulence
    | KOmegaSSTTurbulence
    | SpalartAllmarasTurbulence
    | SmagorinskyTurbulence
    | WALETurbulence
    | SigmaTurbulence,
    Field(discriminator="model"),
    BeforeValidator(_default_turbulence_model),
]


# ---------------------------------------------------------------------------
# Boussinesq configuration
# ---------------------------------------------------------------------------
class BoussinesqConfig(OpenFoamModel, frozen=True):
    """Buoyant incompressible heat: density ratio, gravity, and Prandtl.

    ``beta`` and ``TRef`` define ``rhok = 1 - beta*(T - TRef)``.
    ``Pr`` and ``Prt`` define ``alphaEff = nu/Pr + alphat`` with
    ``alphat = nut/Prt`` away from walls. ``rhoCpRef`` converts physical
    wall heat fluxes / HTC and radiation sources into the kinematic
    temperature equation. ``g`` and optional ``hRef`` set the
    hydrostatic potential. The solved pressure is kinematic ``p_rgh``.
    ``beta``, ``TRef``, ``Pr``, ``Prt``, ``rhoCpRef`` and ``hRef`` are
    bindable; ``g`` stays on this configuration because a property
    binding is a scalar.
    """

    beta: float
    t_ref: float = Field(alias="TRef")
    pr: float = Field(alias="Pr", gt=0)
    prt: float = Field(alias="Prt", gt=0)
    rho_cp_ref: float = Field(default=1.0, alias="rhoCpRef", gt=0)
    g: Float3 = (0.0, -9.81, 0.0)
    h_ref: float = Field(default=0.0, alias="hRef")


class RadiationConfig(OpenFoamModel, frozen=True):
    """Radiation settings for single-region Boussinesq heat.

    Only ``none`` and ``P1`` are supported. Multi-region CHT radiation is
    out of scope for axis-projected single-fluid meshes. With ``model:
    P1``, the floats ``a``, ``e``, ``E``, ``sigma`` and ``sigmaEff`` are
    bindable properties.

    ``a``, ``e`` and ``sigmaEff`` have units ``1/m``; ``E`` is ``W/m^3``
    and ``sigma`` is ``W/(m^2 K^4)``. Here ``e`` is the volumetric emission
    coefficient, distinct from the dimensionless emissivity of a wall.
    """

    model: RadiationModelType = RadiationModelType.NONE
    absorptivity: float = Field(default=0.0, alias="a", ge=0)
    emissivity: float = Field(default=0.0, alias="e", ge=0)
    emission_contribution: float = Field(default=0.0, alias="E", ge=0)
    sigma: float = Field(default=5.670367e-8, gt=0)
    scatter: float = Field(default=0.0, alias="sigmaEff", ge=0)


def active_radiation(config: RadiationConfig | None) -> RadiationConfig | None:
    """Treat omitted radiation and an explicit ``none`` model alike."""
    if config is None or config.model is RadiationModelType.NONE:
        return None
    return config


class PropertiesConfig(BaseModel, frozen=True):
    """Transport, turbulence, buoyancy and radiation of one case."""

    transport: TransportConfig
    turbulence: TurbulenceConfig
    boussinesq: BoussinesqConfig | None = None
    radiation: RadiationConfig | None = None
