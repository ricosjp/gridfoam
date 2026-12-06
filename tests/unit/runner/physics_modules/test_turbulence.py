"""TurbulenceModule: fields the configured closure declares."""

from __future__ import annotations

from collections.abc import Callable

from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import K
from gridfoam.runner.physics_modules import FieldRequirement, TurbulenceModule
from gridfoam.utils.dimensions import dimTurbulentKineticEnergy

type CaseLoader = Callable[..., GridfoamConfig]


class TestNumerics:
    def test_transported_fields_are_required_with_their_dimension(
        self, load_case: CaseLoader
    ) -> None:
        config = load_case("ras/simple_k_epsilon.yaml")
        module = TurbulenceModule(config.simulator.flow_properties.turbulence)
        assert module.fields()[K] == FieldRequirement(
            dimTurbulentKineticEnergy, (), solved=True, transient=True
        )
