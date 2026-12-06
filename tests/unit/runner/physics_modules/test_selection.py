"""select_modules: which physics modules a case enables, and their order."""

from __future__ import annotations

from collections.abc import Callable

import pytest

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

type CaseLoader = Callable[..., GridfoamConfig]


def _memories(config: GridfoamConfig) -> set[str]:
    return {
        name
        for module in select_modules(config)
        for name in module.memory_fields()
    }


def _reported(config: GridfoamConfig) -> list[str]:
    return [
        name
        for module in select_modules(config)
        for name in module.reported_fields()
    ]


def _with_p_rgh(config: GridfoamConfig) -> GridfoamConfig:
    """Copy of ``config`` whose pressure condition is named ``p_rgh``."""
    conditions = dict(config.simulator.conditions)
    conditions[P_RGH] = conditions.pop(PRESSURE)
    simulator = config.simulator.model_copy(update={"conditions": conditions})
    return config.model_copy(update={"simulator": simulator})


class TestNumerics:
    def test_laminar_flow_selects_flow_equations_and_turbulence(
        self, load_case: CaseLoader
    ) -> None:
        modules = select_modules(load_case("laminar/simple.yaml"))
        assert [type(m) for m in modules] == [
            FlowModule,
            EquationsModule,
            TurbulenceModule,
        ]

    def test_boussinesq_case_adds_heat_module_last(
        self, load_case: CaseLoader
    ) -> None:
        modules = select_modules(load_case("heat/simple_boussinesq.yaml"))
        assert isinstance(modules[-1], HeatModule)

    @pytest.mark.parametrize(
        ("rename", "pressure"),
        [(False, PRESSURE), (True, P_RGH)],
        ids=["p", "p_rgh"],
    )
    def test_flow_pressure_follows_the_configured_name(
        self, load_case: CaseLoader, rename: bool, pressure: FieldName
    ) -> None:
        config = load_case("heat/simple_boussinesq.yaml")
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
        self, load_case: CaseLoader, asset: str, memories: set[str]
    ) -> None:
        assert _memories(load_case(asset)) == memories

    @pytest.mark.parametrize(
        ("asset", "radiation", "last"),
        [
            ("ras/simple_k_epsilon.yaml", False, [K, EPSILON]),
            ("heat/simple_boussinesq.yaml", False, [TEMPERATURE]),
            (
                "heat/simple_boussinesq.yaml",
                True,
                [TEMPERATURE, INCIDENT_RADIATION],
            ),
        ],
        ids=["k-epsilon", "boussinesq", "boussinesq-radiation"],
    )
    def test_reported_fields_follow_the_models(
        self,
        load_case: CaseLoader,
        asset: str,
        radiation: bool,
        last: list[FieldName],
    ) -> None:
        """Flow reports first; the last enabled model reports last."""
        reported = _reported(load_case(asset, radiation=radiation))
        assert reported[:2] == [VELOCITY, PRESSURE]
        assert reported[-len(last) :] == last
