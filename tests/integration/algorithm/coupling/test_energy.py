"""Boussinesq heat as a coupled stage of the flow algorithms."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

from gridfoam.algorithm import CouplingState, StepTime
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import PHI, RHOK, TEMPERATURE, VELOCITY
from gridfoam.runner.runner import Runner
from gridfoam.runner.simulation import Simulation

_CASE = Path(__file__).parents[4] / "assets" / "heat" / "simple_boussinesq.yaml"


def _heated(tmp_path: Path, *, transient: bool) -> Simulation:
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
