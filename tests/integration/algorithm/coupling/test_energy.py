"""Boussinesq heat as a coupled stage of the flow algorithms."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import yaml
from tests.helpers.fields import uniform_patches

from gridfoam.algorithm import CouplingState, StepTime
from gridfoam.boundary.conditions.basic import ZeroGradientBC
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import ALPHA_T, PHI, RHOK, TEMPERATURE, VELOCITY
from gridfoam.runner.runner import Runner
from gridfoam.runner.simulation import Simulation

_CASE = Path(__file__).parents[4] / "assets" / "heat" / "simple_boussinesq.yaml"


def _heat_data(tmp_path: Path, *, transient: bool) -> dict[str, Any]:
    """Small differentially heated cavity on the CPU."""
    data = yaml.safe_load(_CASE.read_text())
    data["fluxel"]["root_resolution"] = [6, 6, 1]
    sim = data["simulator"]
    sim["device"] = "cpu"
    sim["control"]["output"]["output_dir"] = str(tmp_path)
    if transient:
        sim["control"]["deltaT"] = 0.01
        sim["fvSchemes"]["ddtSchemes"]["default"] = "Euler"
        simple = sim["fvSolution"].pop("SIMPLE")
        sim["fvSolution"]["PIMPLE"] = {
            "nOuterCorrectors": 1,
            "pRefCell": simple["pRefCell"],
            "pRefValue": simple["pRefValue"],
        }
    return data


def _heated(tmp_path: Path, *, transient: bool) -> Simulation:
    data = _heat_data(tmp_path, transient=transient)
    return Runner.from_config(GridfoamConfig.model_validate(data)).prepare()


def _state(case: Simulation) -> CouplingState:
    assert case.state.turbulence_state is not None
    flow = (VELOCITY, case.pressure_name)
    return CouplingState(
        case.fields[VELOCITY],
        case.fields[case.pressure_name],
        case.fluxes[PHI],
        case.state.turbulence_state.nu,
        turbulence_state=case.state.turbulence_state,
        fields={n: f for n, f in case.fields.items() if n not in flow},
    )


class TestNumerics:
    def test_relaxed_insulated_wall_keeps_the_cavity_isothermal(
        self, tmp_path: Path
    ) -> None:
        data = _heat_data(tmp_path, transient=True)
        sim = data["simulator"]
        sim["properties"]["boussinesq"]["beta"] = 0.0
        temperature = sim["conditions"]["T"]
        temperature["internal"] = 300.0
        temperature["boundary"]["cold"]["value"] = 300.0
        temperature["boundary"]["hot"] = {
            "type": "externalWallHeatFluxTemperature",
            "patches": ["domain:xMinus"],
            "mode": "flux",
            "q": 0.0,
            "relaxation": 0.5,
        }
        case = Runner.from_config(GridfoamConfig.model_validate(data)).prepare()
        for step in range(1, 4):
            case.step(step, step * 0.01, 0.01, 0.01)
            values = case.fields[TEMPERATURE].data
            torch.testing.assert_close(
                values, torch.full_like(values, 300.0), rtol=0, atol=1e-9
            )

    def test_heat_stage_returns_its_fields_without_touching_the_input(
        self, tmp_path: Path
    ) -> None:
        """New ``T`` and ``rhok`` come back; ``T`` is solved after ``U``."""
        case = _heated(tmp_path, transient=False)
        assert case.algorithm is not None
        state = _state(case)
        before = state.fields[TEMPERATURE]
        result = case.algorithm.step(state, StepTime.steady())
        solved = result.state.fields
        assert solved[TEMPERATURE] is not before
        assert not torch.equal(solved[TEMPERATURE].data, before.data)
        assert RHOK in solved
        # The caller's state and the case dictionary are unchanged.
        assert state.fields[TEMPERATURE] is before
        assert case.fields[TEMPERATURE] is before
        assert [r.name for r in result.records][:2] == ["U", "T"]

    def test_laminar_heat_uses_effective_viscosity_without_a_model(
        self, tmp_path: Path
    ) -> None:
        case = _heated(tmp_path, transient=False)
        assert case.algorithm is not None
        state = _state(case)
        with_model = case.algorithm.step(state, StepTime.steady())
        laminar = replace(
            state, turbulence_state=None, nu_eff=with_model.state.nu_eff
        )
        # Without eddy viscosity the heat stage must clear a stale alphat.
        alphat = state.nu_eff.with_name(ALPHA_T).with_boundary_conditions(
            uniform_patches(state.velocity.grid, ZeroGradientBC())
        )
        laminar = laminar.with_fields({ALPHA_T: alphat})
        without_model = case.algorithm.step(laminar, StepTime.steady())
        assert bool((alphat.data > 0).all())
        assert not bool(without_model.state.fields[ALPHA_T].data.any())
        torch.testing.assert_close(
            without_model.state.fields[TEMPERATURE].data,
            with_model.state.fields[TEMPERATURE].data,
        )

    def test_transient_step_archives_the_starting_temperature(
        self, tmp_path: Path
    ) -> None:
        case = _heated(tmp_path, transient=True)
        assert case.algorithm is not None
        result = case.algorithm.step(_state(case), StepTime.transient(0.01))
        temperature = result.state.fields[TEMPERATURE]
        assert temperature.old_time is not None
        torch.testing.assert_close(
            temperature.old_time.data, case.fields[TEMPERATURE].data
        )
