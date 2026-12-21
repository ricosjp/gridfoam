"""select_modules: which physics modules a case enables, and their order."""

from __future__ import annotations

import pytest
from tests.helpers.cases import load_asset

from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import (
    EPSILON,
    INCIDENT_RADIATION,
    P_RGH,
    PRESSURE,
    TEMPERATURE,
    VELOCITY,
    FieldName,
    K,
)
from gridfoam.runner.physics_modules import (
    EquationsModule,
    FlowModule,
    HeatModule,
    TurbulenceModule,
    select_modules,
)


def _memories(config: GridfoamConfig) -> set[str]:
    return {
        name
        for module in select_modules(config)
        for name, requirement in module.fields().items()
        if requirement.memory
    }


def _reported(config: GridfoamConfig) -> list[str]:
    return [
        name
        for module in select_modules(config)
        for name, requirement in module.fields().items()
        if requirement.reported
    ]


def _with_p_rgh(config: GridfoamConfig) -> GridfoamConfig:
    """Copy of ``config`` whose pressure condition is named ``p_rgh``."""
    conditions = dict(config.simulator.conditions)
    conditions[P_RGH] = conditions.pop(PRESSURE)
    simulator = config.simulator.model_copy(update={"conditions": conditions})
    return config.model_copy(update={"simulator": simulator})


class TestNumerics:
    def test_laminar_flow_selects_flow_equations_and_turbulence(self) -> None:
        modules = select_modules(load_asset("laminar/simple.yaml"))
        assert [type(m) for m in modules] == [
            FlowModule,
            EquationsModule,
            TurbulenceModule,
        ]

    def test_boussinesq_case_adds_heat_module_last(self) -> None:
        modules = select_modules(load_asset("heat/simple_boussinesq.yaml"))
        assert isinstance(modules[-1], HeatModule)

    @pytest.mark.parametrize(
        ("rename", "pressure"),
        [(False, PRESSURE), (True, P_RGH)],
        ids=["p", "p_rgh"],
    )
    def test_flow_pressure_follows_the_configured_name(
        self, rename: bool, pressure: FieldName
    ) -> None:
        config = load_asset("heat/simple_boussinesq.yaml")
        flow = select_modules(_with_p_rgh(config) if rename else config)[0]
        assert isinstance(flow, FlowModule)
        assert flow.pressure == pressure

    @pytest.mark.parametrize(
        ("asset", "memories"),
        [
            ("laminar/simple.yaml", {"U"}),
            ("ras/simple_k_epsilon.yaml", {"U", "k", "epsilon"}),
            ("heat/simple_boussinesq.yaml", {"U", "T"}),
        ],
        ids=["laminar", "k-epsilon", "boussinesq"],
    )
    def test_histories_come_from_the_enabled_models(
        self, asset: str, memories: set[str]
    ) -> None:
        assert _memories(load_asset(asset)) == memories

    @pytest.mark.parametrize(
        ("asset", "properties", "last"),
        [
            ("ras/simple_k_epsilon.yaml", {}, [K, EPSILON]),
            ("heat/simple_boussinesq.yaml", {}, [TEMPERATURE]),
            (
                "heat/simple_boussinesq.yaml",
                {"radiation": {"model": "P1"}},
                [TEMPERATURE, INCIDENT_RADIATION],
            ),
        ],
        ids=["k-epsilon", "boussinesq", "boussinesq-radiation"],
    )
    def test_reported_fields_follow_the_models(
        self,
        asset: str,
        properties: dict[str, object],
        last: list[FieldName],
    ) -> None:
        """Flow reports first; the last enabled model reports last."""
        reported = _reported(load_asset(asset, **properties))
        assert reported[:2] == [VELOCITY, PRESSURE]
        assert reported[-len(last) :] == last
