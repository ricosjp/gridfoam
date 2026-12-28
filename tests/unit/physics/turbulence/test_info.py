"""Closure metadata and the ``turbulence on/off`` switch."""

from __future__ import annotations

import pytest
from tests.helpers.turbulence import (
    GENERALIZED,
    K_EPSILON,
    REALIZABLE,
    SIGMA,
    SMAGORINSKY,
    SPALART,
    STOKES,
    WALE,
    without_turbulence,
)

from gridfoam.meta.config.property import TurbulenceConfig
from gridfoam.meta.field_names import K
from gridfoam.physics.turbulence.info import (
    TurbulenceModelInfo,
    turbulence_enabled,
)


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
        self, config: TurbulenceConfig
    ) -> None:
        assert turbulence_enabled(config) is True

    @pytest.mark.parametrize(
        "config", [K_EPSILON, REALIZABLE, SPALART, SMAGORINSKY, WALE, SIGMA]
    )
    def test_turbulence_can_be_switched_off(
        self, config: TurbulenceConfig
    ) -> None:
        assert turbulence_enabled(without_turbulence(config)) is False
