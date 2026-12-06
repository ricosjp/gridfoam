"""End-to-end regression of Crank-Nicolson histories across a whole run.

Momentum with ``ddtCorr``, temperature, a user scalar and the transported
turbulence fields each keep their own Crank-Nicolson derivative history,
owned by different packages (``algorithm``, ``physics``, ``runner``).
Each case runs a few PIMPLE steps through ``Runner`` and compares the sum
and sum of squares of every field with values recorded before the history
became immutable, so a change in how any owner stores or advances its
history cannot change the result.

This is not a unit test: the rule for one history level is unit-tested in
``unit/fv/operators/test_ddt.py``, but only a full step shows that every
owner advances its history once and in the right order.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from gridfoam.meta.config import GridfoamConfig
from gridfoam.runner.runner import Runner

_ASSETS = Path(__file__).parents[3] / "assets"
_DT = 0.01
_STEPS = 3


def _transient(data: dict[str, Any], fields: list[str]) -> dict[str, Any]:
    """Turn a SIMPLE asset into a small Crank-Nicolson PIMPLE case."""
    sim = data["simulator"]
    sim["device"] = "cpu"
    sim["control"]["deltaT"] = _DT
    sim["control"]["endTime"] = _DT * _STEPS
    sim["fvSchemes"]["ddtSchemes"]["default"] = "CrankNicolson 0.9"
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
    return data


def _heated(tmp_path: Path) -> dict[str, Any]:
    """Heated cavity with a transient passive scalar ``s``."""
    data = yaml.safe_load(
        (_ASSETS / "heat" / "simple_boussinesq.yaml").read_text()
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
    data = yaml.safe_load((_ASSETS / "ras" / asset).read_text())
    data["fluxel"]["root_resolution"] = [8, 4, 1]
    data["simulator"]["control"]["output"]["output_dir"] = str(tmp_path)
    return _transient(data, ["U", "k", second])


def _run(data: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Sum and sum of squares of each cell field after ``_STEPS`` steps."""
    case = Runner.from_config(GridfoamConfig.model_validate(data)).prepare()
    for index in range(1, _STEPS + 1):
        case.step(index, index * _DT, _DT, _DT)
    return {
        str(name): (float(field.data.sum()), float((field.data**2).sum()))
        for name, field in case.fields.items()
    }


# Recorded before the history became immutable; sum and sum of squares.
_EXPECTED: dict[str, dict[str, tuple[float, float]]] = {
    "heated": {
        "U": (-0.022563916314149113, 34.89824991012358),
        "p": (2264.3253899230126, 372212.0474079787),
        "T": (18.011348371326996, 10.663789397492518),
        "s": (18.00021872136791, 9.891744228246658),
    },
    "k_epsilon": {
        "U": (31.99080550725603, 31.98229729930002),
        "p": (2.954879461343357, 0.36401057025416667),
        "k": (2.832837544221209, 0.25148744195923334),
        "epsilon": (17.47997907859532, 12.48955583882628),
        "nut": (0.06340151399870765, 0.00017462159686350802),
    },
    "k_omega_sst": {
        "U": (31.99086401961412, 31.982428303199008),
        "p": (2.951859872818259, 0.3634339208267688),
        "k": (2.870769133783304, 0.2587026929566557),
        "omega": (2014.4629783188475, 186045.48206296333),
        "nut": (0.08724540736478703, 0.0003760336431285679),
    },
}


class TestNumerics:
    @pytest.mark.parametrize(
        ("label", "fields"),
        [
            ("heated", ("U", "p", "T", "s")),
            ("k_epsilon", ("U", "p", "k", "epsilon", "nut")),
            ("k_omega_sst", ("U", "p", "k", "omega", "nut")),
        ],
        ids=["heated", "k-epsilon", "k-omega-sst"],
    )
    def test_fields_match_the_recorded_run(
        self, tmp_path: Path, label: str, fields: tuple[str, ...]
    ) -> None:
        data = {
            "heated": lambda: _heated(tmp_path),
            "k_epsilon": lambda: _ras(
                tmp_path, "simple_k_epsilon.yaml", "epsilon"
            ),
            "k_omega_sst": lambda: _ras(
                tmp_path, "simple_k_omega_sst.yaml", "omega"
            ),
        }[label]()
        got = _run(data)
        for name in fields:
            torch.testing.assert_close(
                torch.tensor(got[name], dtype=torch.float64),
                torch.tensor(_EXPECTED[label][name], dtype=torch.float64),
                rtol=1e-9,
                atol=1e-12,
                msg=f"{label}: {name}",
            )
