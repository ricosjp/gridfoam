"""End-to-end regression of user scalars solved at every stage of a step.

A scalar in each stage (``beforeMomentum``, ``afterPressure`` and
``afterTurbulence``) of a k-epsilon channel diffuses with the turbulent
viscosity, so its result depends on which velocity, flux and ``nut`` the
stage sees. An equations-only case chains a Crank-Nicolson scalar into a
second one that diffuses with the first. Each run goes through ``Runner``
and compares the sum and sum of squares of every field with values
recorded before the runner passed its state as a value, so a change in
how ``Simulation.step`` passes the state between the flow algorithm,
turbulence and user equations cannot change these results.

This is not a unit test: ``test_simulation.py`` checks the hooks and one
step of ``Simulation`` directly, but the stage order is only visible in
the fields a complete step produces.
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
_POISSON = (
    Path(__file__).parents[3] / "examples/extending/custom_equation/case.yaml"
)
_DT = 0.01
_STEPS = 3
_STAGES = {
    "a": "beforeMomentum",
    "b": "afterPressure",
    "c": "afterTurbulence",
}


def _case(tmp_path: Path, *, transient: bool) -> dict[str, Any]:
    """k-epsilon channel with one scalar per stage."""
    data = yaml.safe_load(
        (_ASSETS / "ras" / "simple_k_epsilon.yaml").read_text()
    )
    data["fluxel"]["root_resolution"] = [8, 4, 1]
    sim = data["simulator"]
    sim["device"] = "cpu"
    sim["control"]["output"]["output_dir"] = str(tmp_path)
    solution = sim["fvSolution"]
    for name, stage in _STAGES.items():
        sim["fvSchemes"]["divSchemes"][f"div(phi,{name})"] = "Gauss upwind"
        solution["solvers"][name] = copy.deepcopy(
            solution["solvers"]["(U|k|epsilon)"]
        )
        sim["conditions"][name] = {
            "dimension": "[0 0 0 0 0 0 0]",
            "internal": 0.0,
            "boundary": {
                "inlet": {
                    "type": "fixedValue",
                    "patches": ["domain:xMinus"],
                    "value": 1.0,
                },
                "outlet": {"type": "zeroGradient", "patches": ["domain:xPlus"]},
                "walls": {
                    "type": "fixedValue",
                    "patches": ["domain:yMinus", "domain:yPlus"],
                    "value": 0.0,
                },
                "frontAndBack": {
                    "type": "empty",
                    "patches": ["domain:zMinus", "domain:zPlus"],
                },
            },
        }
        sim.setdefault("equations", []).append(
            {
                "name": f"scalar_{name}",
                "field": name,
                "type": "scalarTransport",
                "stage": stage,
                "is_transient": True,
                "flux": "phi",
                "diffusivity": {"type": "field", "field": "nut"},
                "source": 0.0,
            }
        )
    if transient:
        sim["control"]["deltaT"] = _DT
        sim["control"]["endTime"] = _DT * _STEPS
        sim["fvSchemes"]["ddtSchemes"]["default"] = "Euler"
        simple = solution.pop("SIMPLE")
        solution["PIMPLE"] = {
            "nOuterCorrectors": 2,
            "nCorrectors": 2,
            "pRefCell": simple["pRefCell"],
            "pRefValue": simple["pRefValue"],
        }
        solution["relaxationFactors"] = {
            "equations": {
                f"{name}Final": 1.0 for name in ("U", "k", "epsilon", *_STAGES)
            },
            "fields": {"pFinal": 1.0},
        }
    return data


def _equations_only(tmp_path: Path) -> dict[str, Any]:
    """Two transient scalars without flow, one Crank-Nicolson."""
    data = yaml.safe_load(_POISSON.read_text())
    data["fluxel"]["root_resolution"] = [6, 6, 1]
    sim = data["simulator"]
    sim["control"]["deltaT"] = _DT
    sim["control"]["endTime"] = _DT * _STEPS
    sim["control"]["output"]["output_dir"] = str(tmp_path)
    sim["control"]["output"]["export_field_names"] = ["psi", "q"]
    sim["fvSchemes"]["ddtSchemes"] = {
        "default": "Euler",
        "ddt(psi)": "CrankNicolson 0.9",
    }
    solvers = sim["fvSolution"]["solvers"]
    solvers["q"] = copy.deepcopy(solvers["psi"])
    sim["conditions"]["q"] = copy.deepcopy(sim["conditions"]["psi"])
    # q diffuses with psi, so psi carries the dimension of a diffusivity.
    sim["conditions"]["psi"]["dimension"] = "[0 2 -1 0 0 0 0]"
    sim["conditions"]["psi"]["internal"] = 1.0
    sim["conditions"]["psi"]["boundary"]["walls"]["value"] = 1.0
    sim["equations"] = [
        {
            "name": "psi",
            "field": "psi",
            "type": "scalarTransport",
            "stage": "beforeMomentum",
            "is_transient": True,
            "flux": None,
            "diffusivity": {"type": "constant", "value": 0.2},
            "source": 1.0,
        },
        {
            "name": "q",
            "field": "q",
            "type": "scalarTransport",
            "is_transient": True,
            "flux": None,
            "diffusivity": {"type": "field", "field": "psi"},
            "source": 2.0,
        },
    ]
    return data


def _run(data: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Sum and sum of squares of each cell field after ``_STEPS`` steps."""
    case = Runner.from_config(GridfoamConfig.model_validate(data)).prepare()
    for index in range(1, _STEPS + 1):
        case.step(index, index * _DT, _DT, _DT)
    return {
        str(name): (float(field.data.sum()), float((field.data**2).sum()))
        for name, field in case.fields.items()
    }


# Recorded before the runner passed its state as a value.
_EXPECTED: dict[str, dict[str, tuple[float, float]]] = {
    "pimple": {
        "U": (31.99109192974565, 31.98285523810527),
        "p": (2.9567285700333095, 0.36447133107185614),
        "k": (2.847614409747095, 0.25411866216933754),
        "epsilon": (17.015324187986206, 12.314270307995004),
        "nut": (0.07161254507552867, 0.00023116064381271695),
        "nuEff": (0.07193254507552868, 0.00023259609471422754),
        "a": (0.9458942889552254, 0.1706344711362014),
        "b": (0.9458936244930355, 0.1706342123892119),
        "c": (0.9312651148534399, 0.17167769950367365),
    },
    "simple": {
        "U": (32.08706296282118, 32.20320167299104),
        "p": (3.0712107926806365, 0.4040062201198514),
        "k": (1.5175347997480437, 0.07608352768050451),
        "epsilon": (8.79475826119993, 3.0716932698933346),
        "nut": (0.03469148440010719, 6.299800008071583e-05),
        "nuEff": (0.0350114844001072, 6.369502976871797e-05),
        "a": (29.719115391552958, 27.667799614349274),
        "b": (29.722115822101614, 27.67263444051867),
        "c": (29.888685662126335, 27.967802716507514),
    },
    "equations": {
        "psi": (36.939165070918435, 37.903218785215564),
        "q": (1.2459245812027167, 0.04823091129074178),
    },
}


class TestNumerics:
    @pytest.mark.parametrize(
        "label",
        ["pimple", "simple", "equations"],
        ids=["pimple-stages", "simple-stages", "equations-only"],
    )
    def test_fields_match_the_recorded_run(
        self, tmp_path: Path, label: str
    ) -> None:
        data = (
            _equations_only(tmp_path)
            if label == "equations"
            else _case(tmp_path, transient=label == "pimple")
        )
        result = _run(data)
        expected = _EXPECTED[label]
        assert set(expected) <= set(result)
        for name, (total, squares) in expected.items():
            torch.testing.assert_close(
                torch.tensor(result[name]),
                torch.tensor((total, squares)),
                rtol=1e-9,
                atol=1e-12,
                msg=name,
            )
