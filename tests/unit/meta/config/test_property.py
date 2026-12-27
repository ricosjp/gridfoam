"""Viscosity bounds, omitted laminar models and heat properties."""

from __future__ import annotations

import pytest
from pydantic import TypeAdapter

from gridfoam.meta.config.base import OpenFoamModel
from gridfoam.meta.config.property import (
    ArrheniusTransportConfig,
    BirdCarreauCoeffs,
    BirdCarreauTransportConfig,
    CassonCoeffs,
    CassonTransportConfig,
    ConstantStrainFunction,
    CrossPowerLawCoeffs,
    GeneralizedNewtonianTurbulence,
    HerschelBulkleyCoeffs,
    NewtonianCoeffs,
    PowerLawTransportConfig,
    PropertiesConfig,
    StrainRateFunctionTransportConfig,
    TransportConfig,
    TurbulenceConfig,
)
from gridfoam.meta.enums import (
    LaminarModelType,
    RASModelType,
    StrainFunctionType,
    TransportModelType,
)

_TRANSPORT = TypeAdapter(TransportConfig)
_TURBULENCE = TypeAdapter(TurbulenceConfig)


class TestErrorHandling:
    """Viscosity clips and turbulence entries that name no model."""

    @pytest.mark.parametrize(
        "payload",
        [
            {
                "type": "powerLaw",
                "k": 1.0,
                "n": 0.5,
                "nuMin": 2.0,
                "nuMax": 1.0,
            },
            {
                "type": "Casson",
                "m": 1.0,
                "tau0": 0.1,
                "nuMin": 3.0,
                "nuMax": 1.0,
            },
        ],
    )
    def test_rejects_nu_min_above_nu_max(
        self, payload: dict[str, object]
    ) -> None:
        with pytest.raises(
            ValueError, match="nuMin must be less than or equal to nuMax"
        ):
            _TRANSPORT.validate_python(payload)

    @pytest.mark.parametrize(
        ("nu", "match"),
        [
            (0.0, "greater than 0"),
            (-1.0e-5, "greater than 0"),
            (float("inf"), "finite"),
            (float("nan"), "finite"),
        ],
    )
    def test_newtonian_nu_must_be_finite_and_positive(
        self, nu: float, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            _TRANSPORT.validate_python({"type": "Newtonian", "nu": nu})

    def test_ras_without_a_model_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="model"):
            _TURBULENCE.validate_python({"simulationType": "RAS"})

    def test_generalized_newtonian_without_viscosity_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            _TURBULENCE.validate_python(
                {
                    "simulationType": "laminar",
                    "model": "generalizedNewtonian",
                }
            )

    @pytest.mark.parametrize(
        ("field", "value"),
        [("Pr", 0.0), ("Prt", -1.0), ("rhoCpRef", 0.0)],
    )
    def test_boussinesq_rejects_non_positive_coefficient(
        self, field: str, value: float
    ) -> None:
        payload = {
            "transport": {"type": "Newtonian", "nu": 1.0e-3},
            "turbulence": {"simulationType": "laminar", "model": "Stokes"},
            "boussinesq": {
                "beta": 1.0e-3,
                "TRef": 300.0,
                "Pr": 0.7,
                "Prt": 0.85,
                field: value,
            },
        }
        with pytest.raises(ValueError, match="greater than 0"):
            PropertiesConfig.model_validate(payload)

    def test_rejects_negative_absorptivity(self) -> None:
        with pytest.raises(ValueError, match="greater than or equal to 0"):
            PropertiesConfig.model_validate(
                {
                    "transport": {"type": "Newtonian", "nu": 1.0e-3},
                    "turbulence": {"simulationType": "laminar"},
                    "radiation": {"a": -0.1},
                }
            )


class TestNumerics:
    """Parsed coefficients and the laminar model filled in when omitted."""

    def test_power_law_accepts_equal_clip_bounds(self) -> None:
        """``nuMin == nuMax`` is the inclusive edge of the clip check."""
        parsed = _TRANSPORT.validate_python(
            {
                "type": "powerLaw",
                "k": 0.25,
                "n": 0.5,
                "nuMin": 1.0,
                "nuMax": 1.0,
            }
        )
        assert isinstance(parsed, PowerLawTransportConfig)
        assert parsed.k == pytest.approx(0.25)
        assert parsed.n == pytest.approx(0.5)
        assert parsed.nu_min == pytest.approx(1.0)
        assert parsed.nu_max == pytest.approx(1.0)

    def test_casson_keeps_coefficients_and_clip_bounds(self) -> None:
        parsed = _TRANSPORT.validate_python(
            {
                "type": "Casson",
                "m": 0.5,
                "tau0": 0.25,
                "nuMin": 1.0,
                "nuMax": 2.0,
            }
        )
        assert isinstance(parsed, CassonTransportConfig)
        assert parsed.m == pytest.approx(0.5)
        assert parsed.tau0 == pytest.approx(0.25)
        assert parsed.nu_min == pytest.approx(1.0)
        assert parsed.nu_max == pytest.approx(2.0)

    def test_omitted_laminar_model_is_stokes(self) -> None:
        parsed = _TURBULENCE.validate_python({"simulationType": "laminar"})
        assert parsed.model is LaminarModelType.STOKES

    def test_bird_carreau_viscosity_needs_strain_rate(self) -> None:
        parsed = _TURBULENCE.validate_python(
            {
                "simulationType": "laminar",
                "model": "generalizedNewtonian",
                "viscosity": {
                    "type": "BirdCarreau",
                    "nu0": 1.0,
                    "nuInf": 0.25,
                    "k": 2.0,
                    "n": 0.5,
                    "a": 1.5,
                },
            }
        )
        assert isinstance(parsed, GeneralizedNewtonianTurbulence)
        law = parsed.viscosity
        assert isinstance(law, BirdCarreauTransportConfig)
        assert law.type is TransportModelType.BIRD_CARREAU
        assert law.needs_rate is True
        assert law.nu0 == pytest.approx(1.0)
        assert law.nu_inf == pytest.approx(0.25)
        assert law.a == pytest.approx(1.5)

    def test_strain_function_needs_rate_follows_the_function(self) -> None:
        polynomial = StrainRateFunctionTransportConfig.model_validate(
            {
                "type": "strainRateFunction",
                "function": {
                    "type": "polynomial",
                    "coeffs": [[1.0, 0.0], [0.25, 1.0]],
                },
            }
        )
        constant = StrainRateFunctionTransportConfig.model_validate(
            {
                "type": "strainRateFunction",
                "function": {"type": "constant", "value": 0.5},
            }
        )
        assert polynomial.needs_rate is True
        assert polynomial.function.type is StrainFunctionType.POLYNOMIAL
        assert polynomial.function.coeffs == [(1.0, 0.0), (0.25, 1.0)]
        function = constant.function
        assert isinstance(function, ConstantStrainFunction)
        assert constant.needs_rate is False
        assert function.value == pytest.approx(0.5)

    def test_arrhenius_round_trip_keeps_base_and_factor(self) -> None:
        config = ArrheniusTransportConfig.model_validate(
            {
                "type": "ArrheniusNewtonian",
                "base": NewtonianCoeffs(nu=0.01),
                "arrhenius": {"alpha": 0.25, "Talpha": 300.0},
            }
        )
        assert (
            ArrheniusTransportConfig.model_validate(config.model_dump())
            == config
        )

    def test_arrhenius_field_defaults_to_temperature(self) -> None:
        parsed = ArrheniusTransportConfig.model_validate(
            {
                "type": "ArrheniusNewtonian",
                "nu": 0.01,
                "alpha": 0.25,
                "Talpha": 300.0,
            }
        )
        assert isinstance(parsed.base, NewtonianCoeffs)
        assert parsed.base.nu == pytest.approx(0.01)
        assert parsed.arrhenius.alpha == pytest.approx(0.25)
        assert parsed.arrhenius.t_alpha == pytest.approx(300.0)
        assert parsed.arrhenius.field == "T"
        assert parsed.rescales_stored

    @pytest.mark.parametrize(
        ("entry", "base"),
        [
            ({"type": "ArrheniusNewtonian", "nu": 0.01}, NewtonianCoeffs),
            (
                {
                    "type": "ArrheniusBirdCarreau",
                    "nu0": 1.0,
                    "nuInf": 0.1,
                    "k": 1.0,
                    "n": 0.5,
                    "a": 2.0,
                },
                BirdCarreauCoeffs,
            ),
            (
                {
                    "type": "ArrheniusCrossPowerLaw",
                    "nu0": 1.0,
                    "nuInf": 0.1,
                    "m": 1.0,
                    "n": 0.5,
                },
                CrossPowerLawCoeffs,
            ),
            (
                {
                    "type": "ArrheniusHerschelBulkley",
                    "k": 1.0,
                    "n": 0.5,
                    "tau0": 0.1,
                    "nu0": 1.0,
                },
                HerschelBulkleyCoeffs,
            ),
            (
                {
                    "type": "ArrheniusCasson",
                    "m": 1.0,
                    "tau0": 0.1,
                    "nuMin": 0.0,
                    "nuMax": 1.0,
                },
                CassonCoeffs,
            ),
        ],
    )
    def test_arrhenius_keeps_the_flat_case_file_form(
        self, entry: dict[str, object], base: type[OpenFoamModel]
    ) -> None:
        flat = {**entry, "alpha": 0.25, "Talpha": 300.0, "field": "T"}
        parsed = _TRANSPORT.validate_python(flat)
        assert isinstance(parsed, ArrheniusTransportConfig)
        assert type(parsed.base) is base
        assert parsed.model_dump(by_alias=True, mode="json") == flat
        assert _TRANSPORT.validate_python(parsed.model_dump()) == parsed

    def test_k_epsilon_coefficients_are_read_by_alias(self) -> None:
        parsed = _TURBULENCE.validate_python(
            {
                "simulationType": "RAS",
                "model": "kEpsilon",
                "C1": 1.5,
                "sigmaEps": 1.1,
            }
        )
        assert parsed.model is RASModelType.K_EPSILON
        assert parsed.C1 == pytest.approx(1.5)
        assert parsed.sigma_eps == pytest.approx(1.1)
