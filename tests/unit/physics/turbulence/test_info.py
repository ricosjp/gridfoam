"""Static registry of the turbulence closures."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
from pydantic import TypeAdapter

from gridfoam.meta.config.property import TurbulenceConfig
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import EPSILON, NU_TILDA, OMEGA, K
from gridfoam.meta.term_names import (
    cross_diffusion_name,
    dilatation_name,
    dissipation_name,
    production_name,
)
from gridfoam.physics.turbulence.info import turbulence_enabled
from gridfoam.physics.turbulence.registry import (
    TURBULENCE_MODELS,
    model_info,
    solves_transport,
)

ADAPTER: TypeAdapter[TurbulenceConfig] = TypeAdapter(TurbulenceConfig)

STOKES = {"simulationType": "laminar"}
GENERALIZED = {
    "simulationType": "laminar",
    "model": "generalizedNewtonian",
    "viscosity": {
        "type": "CrossPowerLaw",
        "nu0": 0.4,
        "nuInf": 0.02,
        "m": 3.0,
        "n": 1.5,
    },
}
K_EPSILON = {"simulationType": "RAS", "model": "kEpsilon"}
REALIZABLE = {"simulationType": "RAS", "model": "realizableKE"}
SST = {"simulationType": "RAS", "model": "kOmegaSST"}
SPALART = {"simulationType": "RAS", "model": "SpalartAllmaras"}
SMAGORINSKY = {"simulationType": "LES", "model": "Smagorinsky"}
WALE = {"simulationType": "LES", "model": "WALE"}
SIGMA = {"simulationType": "LES", "model": "sigma"}


def _model(data: Mapping[str, Any], **overrides: object) -> TurbulenceConfig:
    return ADAPTER.validate_python({**data, **overrides})


class TestErrorHandling:
    @pytest.mark.untyped_input
    def test_unregistered_closure_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="not a registered turbulence"):
            model_info(object())  # type: ignore[arg-type]

    @pytest.mark.untyped_input
    def test_unregistered_closure_blocks_the_transport_queries(self) -> None:
        with pytest.raises(ValueError, match="not a registered turbulence"):
            solves_transport(object())  # type: ignore[arg-type]


class TestNumerics:
    def test_every_closure_class_is_registered(self) -> None:
        configs = [
            STOKES,
            GENERALIZED,
            K_EPSILON,
            REALIZABLE,
            SST,
            SPALART,
            SMAGORINSKY,
            WALE,
            SIGMA,
        ]
        assert {type(_model(c)) for c in configs} == set(TURBULENCE_MODELS)

    @pytest.mark.parametrize(
        ("config", "transported", "distance", "gradient"),
        [
            (STOKES, (), False, False),
            (GENERALIZED, (), False, True),
            (K_EPSILON, (K, EPSILON), False, False),
            (REALIZABLE, (K, EPSILON), False, True),
            (SST, (K, OMEGA), True, True),
            (SPALART, (NU_TILDA,), True, False),
            (SMAGORINSKY, (), False, True),
            (WALE, (), False, True),
            (SIGMA, (), False, True),
        ],
    )
    def test_requirements_of_each_closure(
        self,
        config: dict[str, object],
        transported: tuple[str, ...],
        distance: bool,
        gradient: bool,
    ) -> None:
        info = model_info(_model(config))
        assert info.transported == transported
        assert info.needs_wall_distance is distance
        assert info.needs_gradient is gradient

    @pytest.mark.parametrize(
        "config", [STOKES, GENERALIZED, SMAGORINSKY, WALE, SIGMA]
    )
    def test_algebraic_closures_have_no_transport_terms(
        self, config: dict[str, object]
    ) -> None:
        assert not model_info(_model(config)).terms

    def test_k_epsilon_equations_and_terms(self) -> None:
        terms = model_info(_model(K_EPSILON)).terms
        assert set(terms) == {
            EquationName.TURBULENT_KINETIC_ENERGY,
            EquationName.DISSIPATION_RATE,
        }
        k_terms = terms[EquationName.TURBULENT_KINETIC_ENERGY]
        epsilon_terms = terms[EquationName.DISSIPATION_RATE]
        assert {
            production_name(K),
            dilatation_name(K),
            dissipation_name(K),
        } <= k_terms
        assert {
            production_name(EPSILON),
            dissipation_name(EPSILON),
            dilatation_name(EPSILON),
        } <= epsilon_terms

    def test_realizable_epsilon_equation_has_no_dilatation(self) -> None:
        terms = model_info(_model(REALIZABLE)).terms
        standard = model_info(_model(K_EPSILON)).terms
        epsilon = EquationName.DISSIPATION_RATE
        assert dilatation_name(EPSILON) not in terms[epsilon]
        assert terms[epsilon] | {dilatation_name(EPSILON)} == standard[epsilon]
        assert (
            terms[EquationName.TURBULENT_KINETIC_ENERGY]
            == standard[EquationName.TURBULENT_KINETIC_ENERGY]
        )

    def test_sst_equations_and_terms(self) -> None:
        terms = model_info(_model(SST)).terms
        assert set(terms) == {
            EquationName.TURBULENT_KINETIC_ENERGY,
            EquationName.SPECIFIC_DISSIPATION_RATE,
        }
        omega_terms = terms[EquationName.SPECIFIC_DISSIPATION_RATE]
        assert {
            production_name(OMEGA),
            dilatation_name(OMEGA),
            dissipation_name(OMEGA),
            cross_diffusion_name(OMEGA),
        } <= omega_terms

    def test_spalart_allmaras_has_one_equation(self) -> None:
        terms = model_info(_model(SPALART)).terms
        assert set(terms) == {EquationName.MODIFIED_VISCOSITY}
        assert (
            production_name(NU_TILDA) in terms[EquationName.MODIFIED_VISCOSITY]
        )

    @pytest.mark.parametrize(
        "config",
        [STOKES, GENERALIZED, K_EPSILON, REALIZABLE, SPALART, SMAGORINSKY],
    )
    def test_models_are_enabled_by_default(
        self, config: dict[str, object]
    ) -> None:
        assert turbulence_enabled(_model(config)) is True

    @pytest.mark.parametrize(
        "config", [K_EPSILON, REALIZABLE, SPALART, SMAGORINSKY, WALE, SIGMA]
    )
    def test_turbulence_can_be_switched_off(
        self, config: dict[str, object]
    ) -> None:
        assert turbulence_enabled(_model(config, turbulence=False)) is False

    @pytest.mark.parametrize(
        ("config", "expected"),
        [
            (STOKES, False),
            (GENERALIZED, False),
            (K_EPSILON, True),
            (REALIZABLE, True),
            (SPALART, True),
            (SMAGORINSKY, False),
            (WALE, False),
            (SIGMA, False),
        ],
    )
    def test_only_ras_closures_solve_transport(
        self, config: dict[str, object], expected: bool
    ) -> None:
        assert solves_transport(_model(config)) is expected

    @pytest.mark.parametrize("config", [K_EPSILON, REALIZABLE, SPALART])
    def test_switched_off_ras_solves_nothing(
        self, config: dict[str, object]
    ) -> None:
        model = _model(config, turbulence=False)
        assert solves_transport(model) is False
