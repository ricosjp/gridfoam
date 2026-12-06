"""Physics modules a case enables and the fields they declare."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import (
    EPSILON,
    INCIDENT_RADIATION,
    P_RGH,
    PRESSURE,
    TEMPERATURE,
    VELOCITY,
    K,
)
from gridfoam.runner.physics_modules import (
    EquationsModule,
    FieldRequirement,
    FlowModule,
    HeatModule,
    TurbulenceModule,
    select_modules,
)
from gridfoam.utils.dimensions import dimTurbulentKineticEnergy, dimViscosity

ASSETS = Path(__file__).parents[3] / "assets"


def _case(path: str, *, radiation: bool = False) -> GridfoamConfig:
    data = yaml.safe_load((ASSETS / path).read_text())
    if radiation:
        data["simulator"]["properties"]["radiation"] = {"model": "P1"}
    return GridfoamConfig.model_validate(data)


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


class TestNumerics:
    def test_laminar_flow_selects_flow_equations_and_turbulence(self) -> None:
        modules = select_modules(_case("laminar/simple.yaml"))
        assert [type(m) for m in modules] == [
            FlowModule,
            EquationsModule,
            TurbulenceModule,
        ]

    def test_boussinesq_case_adds_heat_module_last(self) -> None:
        modules = select_modules(_case("heat/simple_boussinesq.yaml"))
        assert isinstance(modules[-1], HeatModule)

    def test_flow_pressure_follows_the_configured_name(self) -> None:
        config = _case("heat/simple_boussinesq.yaml")
        flow = select_modules(config)[0]
        assert isinstance(flow, FlowModule)
        assert flow.pressure == PRESSURE
        conditions = dict(config.simulator.conditions)
        conditions[P_RGH] = conditions.pop(PRESSURE)
        renamed = config.model_copy(
            update={
                "simulator": config.simulator.model_copy(
                    update={"conditions": conditions}
                )
            }
        )
        flow = select_modules(renamed)[0]
        assert isinstance(flow, FlowModule)
        assert flow.pressure == P_RGH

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
        assert _memories(_case(asset)) == memories

    def test_reported_fields_follow_the_models(self) -> None:
        assert _reported(_case("ras/simple_k_epsilon.yaml"))[:2] == [
            VELOCITY,
            PRESSURE,
        ]
        assert _reported(_case("ras/simple_k_epsilon.yaml"))[-2:] == [
            K,
            EPSILON,
        ]
        heated = _reported(_case("heat/simple_boussinesq.yaml"))
        assert heated[-1] == TEMPERATURE
        radiating = _reported(
            _case("heat/simple_boussinesq.yaml", radiation=True)
        )
        assert radiating[-2:] == [TEMPERATURE, INCIDENT_RADIATION]

    def test_transported_fields_are_required_with_their_dimension(
        self,
    ) -> None:
        module = select_modules(_case("ras/simple_k_epsilon.yaml"))[2]
        assert module.fields()[K] == FieldRequirement(
            dimTurbulentKineticEnergy, (), solved=True, transient=True
        )

    def test_radiation_needs_a_solver_only_when_enabled(self) -> None:
        off = select_modules(_case("heat/simple_boussinesq.yaml"))[-1]
        on = select_modules(
            _case("heat/simple_boussinesq.yaml", radiation=True)
        )[-1]
        assert not off.fields()[INCIDENT_RADIATION].solved
        assert on.fields()[INCIDENT_RADIATION].solved

    def test_requirements_merge_every_check(self) -> None:
        merged = FieldRequirement(shape=(), solved=True) | FieldRequirement(
            dimViscosity, transient=True
        )
        assert merged == FieldRequirement(
            dimViscosity, (), solved=True, transient=True
        )
