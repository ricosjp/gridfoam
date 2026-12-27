"""HeatModule: Boussinesq temperature fields and optional P1 radiation."""

from __future__ import annotations

import pytest
from tests.helpers.cases import load_asset

from gridfoam.meta.field_names import INCIDENT_RADIATION
from gridfoam.runner.physics_modules import HeatModule


class TestNumerics:
    @pytest.mark.parametrize(
        ("properties", "solved"),
        [
            ({}, False),
            ({"radiation": {"model": "none"}}, False),
            ({"radiation": {"model": "P1"}}, True),
        ],
        ids=["omitted", "radiation-off", "radiation-on"],
    )
    def test_radiation_needs_a_solver_only_when_enabled(
        self, properties: dict[str, object], solved: bool
    ) -> None:
        config = load_asset("heat/simple_boussinesq.yaml", **properties)
        flow = config.simulator.flow_properties
        assert flow.boussinesq is not None
        module = HeatModule(flow.boussinesq, flow.radiation)
        assert module.fields()[INCIDENT_RADIATION].solved is solved
