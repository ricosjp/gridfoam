"""Closure metadata and the ``turbulence on/off`` switch."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
from pydantic import TypeAdapter

from gridfoam.meta.config.property import TurbulenceConfig
from gridfoam.meta.field_names import K
from gridfoam.physics.turbulence.info import (
    TurbulenceModelInfo,
    turbulence_enabled,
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
SPALART = {"simulationType": "RAS", "model": "SpalartAllmaras"}
SMAGORINSKY = {"simulationType": "LES", "model": "Smagorinsky"}
WALE = {"simulationType": "LES", "model": "WALE"}
SIGMA = {"simulationType": "LES", "model": "sigma"}


def _model(data: Mapping[str, Any], **overrides: object) -> TurbulenceConfig:
    return ADAPTER.validate_python({**data, **overrides})


class TestErrorHandling:
    def test_transported_field_without_a_dimension_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="dimensions must name exactly"):
            TurbulenceModelInfo(transported=(K,))


class TestNumerics:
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
