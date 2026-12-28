"""Cell and face histories through PIMPLE pressure and outer corrections."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from tests.helpers.cases import ASSETS
from tests.helpers.time_stepping import (
    DELTA_T,
    OFF_CENTER,
    STEPS,
    converge_solvers,
    crank_nicolson_rate,
)

from gridfoam.core.fields import require_boundary
from gridfoam.fv.operators.div import gauss_div
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import (
    NUT,
    PHI,
    PRESSURE,
    TEMPERATURE,
    VELOCITY,
    FieldName,
    K,
)
from gridfoam.runner.runner import Runner
from gridfoam.runner.state import SimulationState


def _transient(data: dict[str, Any], fields: list[str]) -> dict[str, Any]:
    """Turn a SIMPLE asset into a small Crank-Nicolson PIMPLE case."""
    sim = data["simulator"]
    sim["device"] = "cpu"
    sim["control"]["deltaT"] = DELTA_T
    sim["control"]["endTime"] = DELTA_T * STEPS
    sim["fvSchemes"]["ddtSchemes"]["default"] = f"CrankNicolson {OFF_CENTER}"
    simple = sim["fvSolution"].pop("SIMPLE")
    sim["fvSolution"]["PIMPLE"] = {
        "nOuterCorrectors": 2,
        "nCorrectors": 2,
        "pRefCell": simple["pRefCell"],
        "pRefValue": simple["pRefValue"],
    }
    sim["fvSolution"]["relaxationFactors"] = {
        "equations": {f"{name}Final": 1.0 for name in fields},
        "fields": {"pFinal": 1.0},
    }
    return converge_solvers(data)


def _heated(tmp_path: Path) -> dict[str, Any]:
    """Heated cavity with a transient passive scalar ``s``."""
    data = yaml.safe_load(
        (ASSETS / "heat" / "simple_boussinesq.yaml").read_text()
    )
    data["fluxel"]["root_resolution"] = [6, 6, 1]
    sim = data["simulator"]
    sim["control"]["output"]["output_dir"] = str(tmp_path)
    sim["fvSchemes"]["divSchemes"]["div(phi,s)"] = "Gauss upwind"
    sim["fvSolution"]["solvers"]["s"] = copy.deepcopy(
        sim["fvSolution"]["solvers"]["T"]
    )
    sim["conditions"]["s"] = copy.deepcopy(sim["conditions"]["T"])
    sim["equations"] = [
        {
            "name": "scalar",
            "field": "s",
            "type": "scalarTransport",
            "is_transient": True,
            "flux": "phi",
            "diffusivity": {"type": "constant", "value": 0.5},
            "source": 0.0,
        }
    ]
    return _transient(data, ["U", "T", "s"])


def _ras(tmp_path: Path, asset: str, second: str) -> dict[str, Any]:
    data = yaml.safe_load((ASSETS / "ras" / asset).read_text())
    data["fluxel"]["root_resolution"] = [8, 4, 1]
    data["simulator"]["control"]["output"]["output_dir"] = str(tmp_path)
    return _transient(data, ["U", "k", second])


def _check_flux_history(
    states: list[SimulationState], current: SimulationState
) -> None:
    """The pressure correction must see the same time levels as momentum."""
    corr = current.history.ddt_corr
    assert corr is not None and corr.steps == len(states)
    assert corr.dphi0 is not None and corr.ub is not None
    torch.testing.assert_close(
        corr.ddt0, current.history.memories[VELOCITY].ddt0
    )
    fluxes = [s.fluxes[PHI] for s in states]
    faces = [require_boundary(s.fields[VELOCITY]).psi for s in states]
    torch.testing.assert_close(
        corr.dphi0.single, crank_nicolson_rate([f.single for f in fluxes])
    )
    torch.testing.assert_close(
        corr.dphi0.domain, crank_nicolson_rate([f.domain for f in fluxes])
    )
    torch.testing.assert_close(
        corr.ub.domain, crank_nicolson_rate([f.domain for f in faces])
    )


def _advance(
    data: dict[str, Any], transported: set[FieldName]
) -> SimulationState:
    """Check each archived field against the actual start of every step."""
    case = Runner.from_config(GridfoamConfig.model_validate(data)).prepare()
    states: list[SimulationState] = []
    for i in range(1, STEPS + 1):
        states.append(case.state)
        result = case.step(i, i * DELTA_T, DELTA_T, DELTA_T)
        assert gauss_div(result.phi.grid, result.phi).abs().max() < 1e-8
        for name in transported:
            samples = [s.fields[name].data for s in states]
            old = result.fields[name].old_time
            assert old is not None
            torch.testing.assert_close(old.data, samples[-1])
            memory = case.state.history.memories[name]
            assert memory.steps == i
            torch.testing.assert_close(
                memory.ddt0, crank_nicolson_rate(samples)
            )
        _check_flux_history(states, case.state)
    return case.state


class TestNumerics:
    def test_heat_and_scalar_histories(self, tmp_path: Path) -> None:
        scalar = FieldName("s")
        result = _advance(_heated(tmp_path), {VELOCITY, TEMPERATURE, scalar})
        x = result.fields[VELOCITY].grid.cell_centers[:, 0]
        hot, cold = x == x.min(), x == x.max()
        for name in (TEMPERATURE, scalar):
            values = result.fields[name].data
            assert values[hot].mean() > values[cold].mean()
        # Buoyancy drives the hot side upward and the cold side downward.
        vertical = result.fields[VELOCITY].data[:, 1]
        assert vertical[hot].mean() > 0 > vertical[cold].mean()

    @pytest.mark.parametrize(
        ("asset", "second"),
        [
            ("simple_k_epsilon.yaml", "epsilon"),
            ("simple_k_omega_sst.yaml", "omega"),
        ],
    )
    def test_turbulent_channel_histories(
        self, tmp_path: Path, asset: str, second: str
    ) -> None:
        dissipation = FieldName(second)
        result = _advance(
            _ras(tmp_path, asset, second), {VELOCITY, K, dissipation}
        )
        for name in (K, dissipation, NUT):
            assert torch.all(result.fields[name].data > 0)
        x = result.fields[VELOCITY].grid.cell_centers[:, 0]
        pressure = result.fields[PRESSURE].data
        assert pressure[x == x.min()].mean() > pressure[x == x.max()].mean()
