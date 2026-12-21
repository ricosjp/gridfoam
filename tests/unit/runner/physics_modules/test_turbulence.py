"""TurbulenceModule: fields the configured closure declares."""

from __future__ import annotations

from tests.helpers.cases import load_asset

from gridfoam.meta.field_names import K
from gridfoam.runner.physics_modules import FieldRequirement, TurbulenceModule
from gridfoam.utils.dimensions import dimTurbulentKineticEnergy


class TestNumerics:
    def test_transported_fields_are_required_with_their_dimension(self) -> None:
        config = load_asset("ras/simple_k_epsilon.yaml")
        module = TurbulenceModule(config.simulator.flow_properties.turbulence)
        assert module.fields()[K] == FieldRequirement(
            dimTurbulentKineticEnergy,
            (),
            solved=True,
            transient=True,
            memory=True,
            reported=True,
        )
