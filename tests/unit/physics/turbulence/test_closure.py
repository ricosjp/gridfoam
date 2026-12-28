"""A registered closure narrows only its own configuration class."""

from __future__ import annotations

import pytest
from tests.helpers.turbulence import K_EPSILON, SPALART

from gridfoam.physics.turbulence.registry import closure_of


class TestErrorHandling:
    def test_narrow_rejects_another_configuration_class(self) -> None:
        with pytest.raises(TypeError, match="is not KEpsilonTurbulence"):
            closure_of(K_EPSILON).narrow(SPALART)
