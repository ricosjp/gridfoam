"""End-to-end regression of Crank-Nicolson histories across a whole run.

Momentum with ``ddtCorr``, temperature, a user scalar and the transported
turbulence fields each keep their own Crank-Nicolson derivative history,
owned by different packages (``algorithm``, ``physics``, ``runner``).
Each case runs a few PIMPLE steps through ``Runner`` and compares the sum
and sum of squares of every field with values recorded before the history
became immutable, so a change in how any owner stores or advances its
history cannot change the result.

Every linear solve is converged to round-off (``tolerance 1e-12``,
``relTol 0``). With the assets' loose ``relTol 0.1`` the result depended
on the order of floating-point sums, which differs between CPUs and BLAS
kernels, by up to ``1e-7``; converged solves agree to about ``1e-11``,
so the comparison can be tight and still hold on any machine.

This is not a unit test: the rule for one history level is unit-tested in
``unit/fv/operators/test_ddt.py``, but only a full step shows that every
owner advances its history once and in the right order.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml
from tests.helpers.cases import ASSETS
from tests.helpers.recorded_run import (
    DELTA_T,
    STEPS,
    assert_recorded_fields,
    converge_solvers,
)


def _transient(data: dict[str, Any], fields: list[str]) -> dict[str, Any]:
    """Turn a SIMPLE asset into a small Crank-Nicolson PIMPLE case."""
    sim = data["simulator"]
    sim["device"] = "cpu"
    sim["control"]["deltaT"] = DELTA_T
    sim["control"]["endTime"] = DELTA_T * STEPS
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


# Recorded before the history became immutable (parent of 403c55d), with
# the converged solvers above; sum and sum of squares.
_EXPECTED: dict[str, dict[str, tuple[float, float]]] = {
    "heated": {
        "U": (-0.0015308825051714159, 35.159941414552506),
        "p": (2283.482258581354, 375249.3375592851),
        "T": (17.999996962235763, 10.66218810106517),
        "s": (17.999996512350222, 9.916596663975103),
    },
    "k_epsilon": {
        "U": (31.990812097123026, 31.98231150127313),
        "p": (2.9535841595404007, 0.36370720523349276),
        "k": (2.8257792693464685, 0.2501676263417586),
        "epsilon": (17.461891734025883, 12.462675951362765),
        "nut": (0.06296896510169402, 0.00017190110218030251),
    },
    "k_omega_sst": {
        "U": (31.990855518003485, 31.982412420863),
        "p": (2.9522299961736005, 0.36354956134287675),
        "k": (2.855733442610948, 0.25579430355895516),
        "omega": (2015.1375705593464, 186244.8233545554),
        "nut": (0.08649288034545335, 0.00036882295025421856),
    },
}


class TestNumerics:
    @pytest.mark.parametrize(
        "label",
        list(_EXPECTED),
        ids=["heated", "k-epsilon", "k-omega-sst"],
    )
    def test_fields_match_the_recorded_run(
        self, tmp_path: Path, label: str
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
        assert_recorded_fields(data, _EXPECTED[label])
