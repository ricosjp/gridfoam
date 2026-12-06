"""HeatModule: Boussinesq temperature fields and optional P1 radiation."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import INCIDENT_RADIATION
from gridfoam.runner.physics_modules import HeatModule

type CaseLoader = Callable[..., GridfoamConfig]


class TestNumerics:
    @pytest.mark.parametrize(
        "radiation", [False, True], ids=["radiation-off", "radiation-on"]
    )
    def test_radiation_needs_a_solver_only_when_enabled(
        self, load_case: CaseLoader, radiation: bool
    ) -> None:
        config = load_case("heat/simple_boussinesq.yaml", radiation=radiation)
        properties = config.simulator.flow_properties
        assert properties.boussinesq is not None
        module = HeatModule(properties.boussinesq, properties.radiation)
        assert module.fields()[INCIDENT_RADIATION].solved is radiation
