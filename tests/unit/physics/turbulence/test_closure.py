"""A registered closure narrows only its own configuration class."""

from __future__ import annotations

import pytest
from pydantic import TypeAdapter

from gridfoam.meta.config.property import TurbulenceConfig
from gridfoam.physics.turbulence.registry import closure_of

ADAPTER: TypeAdapter[TurbulenceConfig] = TypeAdapter(TurbulenceConfig)
K_EPSILON = ADAPTER.validate_python(
    {"simulationType": "RAS", "model": "kEpsilon"}
)
SPALART = ADAPTER.validate_python(
    {"simulationType": "RAS", "model": "SpalartAllmaras"}
)


class TestErrorHandling:
    def test_narrow_rejects_another_configuration_class(self) -> None:
        with pytest.raises(TypeError, match="is not KEpsilonTurbulence"):
            closure_of(K_EPSILON).narrow(SPALART)
