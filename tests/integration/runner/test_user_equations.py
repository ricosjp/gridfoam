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

Every linear solve is converged to round-off (``tolerance 1e-12``,
``relTol 0``). With the asset's loose ``relTol 0.1`` the result depended
on the order of floating-point sums, which differs between CPUs and BLAS
kernels, by up to ``2e-3`` in the SIMPLE case; converged solves agree to
about ``1e-13``, so the comparison can be tight and still hold on any
machine.

This is not a unit test: ``test_simulation.py`` checks the hooks and one
step of ``Simulation`` directly, but the stage order is only visible in
the fields a complete step produces.
"""

from __future__ import annotations

import copy
import csv
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from gridfoam.equation.context import SolvePass
from gridfoam.linalg.performance import SolveRecords
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.enums import EquationStage
from gridfoam.meta.field_names import NUT, FieldName, K
from gridfoam.runner._equations import UserEquations
from gridfoam.runner.runner import Runner
from gridfoam.runner.state import CaseState

_ASSETS = Path(__file__).parents[3] / "assets"
_POISSON = (
    Path(__file__).parents[3] / "examples/extending/custom_equation/case.yaml"
)
_DT = 0.01
_STEPS = 3
# Far above the ~1e-13 spread of converged solves across summation orders,
# far below any change in the stage order or the state passed between them.
_RTOL = 1e-8
_STAGES = {
    "a": "beforeMomentum",
    "b": "afterPressure",
    "c": "afterTurbulence",
}


def _converged(data: dict[str, Any]) -> dict[str, Any]:
    """Converge every linear solve to round-off."""
    for solver in data["simulator"]["fvSolution"]["solvers"].values():
        solver["tolerance"] = 1e-12
        solver["relTol"] = 0.0
    return data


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
    return _converged(data)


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
    return _converged(data)


def _run(data: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Sum and sum of squares of each cell field after ``_STEPS`` steps."""
    case = Runner.from_config(GridfoamConfig.model_validate(data)).prepare()
    for index in range(1, _STEPS + 1):
        case.step(index, index * _DT, _DT, _DT)
    return {
        str(name): (float(field.data.sum()), float((field.data**2).sum()))
        for name, field in case.fields.items()
    }


# Recorded before the runner passed its state as a value (parent of
# 1587159), with the converged solvers above.
_EXPECTED: dict[str, dict[str, tuple[float, float]]] = {
    "pimple": {
        "U": (31.991095843648534, 31.982864198654216),
        "p": (2.956329315721075, 0.3643933931403318),
        "k": (2.840353583629242, 0.25274157783042256),
        "epsilon": (17.01333208474311, 12.316062338957956),
        "nut": (0.07103975095620542, 0.00022692151232324762),
        "nuEff": (0.07135975095620542, 0.00022834550734237172),
        "a": (0.9567114190643338, 0.1714323453461144),
        "b": (0.9567118737393345, 0.17143244128833682),
        "c": (0.9567867877610576, 0.17181884028079217),
    },
    "simple": {
        "U": (32.087889703246915, 32.20464350029653),
        "p": (3.024974358449018, 0.393338832327326),
        "k": (1.4770617815733962, 0.07285967740876452),
        "epsilon": (8.595409436472726, 2.9451355763343194),
        "nut": (0.03263188387946605, 5.474470719420388e-05),
        "nuEff": (0.03295188387946605, 5.5400544871793204e-05),
        "a": (29.726974069300045, 27.683554888549534),
        "b": (29.718412022665362, 27.668169009259344),
        "c": (29.886476958148844, 27.965547569351017),
    },
    "equations": {
        "psi": (36.939165070918435, 37.903218785215564),
        "q": (1.2459245812027167, 0.04823091129074178),
    },
}


class TestNumerics:
    @pytest.mark.parametrize("outer", [1, 2])
    @pytest.mark.parametrize("final_only", [False, True])
    def test_pressure_stage_reads_current_turbulence(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        outer: int,
        final_only: bool,
    ) -> None:
        data = _case(tmp_path, transient=True)
        data["simulator"]["fvSolution"]["PIMPLE"].update(
            nOuterCorrectors=outer, turbOnFinalIterOnly=final_only
        )
        case = Runner.from_config(GridfoamConfig.model_validate(data)).prepare()
        solve = case.user_equations.solve
        views: dict[EquationStage, CaseState] = {}

        def observe(
            _equations: UserEquations,
            state: CaseState,
            stage: EquationStage,
            dt: float,
            solve_pass: SolvePass | None = None,
        ) -> tuple[CaseState, SolveRecords]:
            model = state.turbulence_state
            assert model is not None and model.nut is not None
            assert stage not in views
            views[stage] = state
            for name, field in ((NUT, model.nut), (K, model.transported[K])):
                torch.testing.assert_close(state.fields[name].data, field.data)
            if stage is EquationStage.AFTER_PRESSURE:
                model.nut.data.requires_grad_()
            return solve(state, stage, dt, solve_pass or SolvePass())

        monkeypatch.setattr(UserEquations, "solve", observe)
        result = case.step(1, _DT, _DT, _DT)
        assert list(views) == list(EquationStage)
        before = views[EquationStage.BEFORE_MOMENTUM]
        pressure = views[EquationStage.AFTER_PRESSURE]
        for name in (K, NUT):
            changed = not torch.equal(
                pressure.fields[name].data, before.fields[name].data
            )
            assert changed == (outer == 2 and not final_only)
            assert (
                result.fields[name]
                is views[EquationStage.AFTER_TURBULENCE].fields[name]
            )

        # Replay the final pressure hook at fixed flux and boundary values.
        b = FieldName("b")
        model = pressure.turbulence_state
        assert model is not None and model.nut is not None
        nut = model.nut

        def scalar(offset: float) -> torch.Tensor:
            perturbed = replace(nut, data=nut.data.detach() + offset)
            solved, _ = solve(
                pressure.with_fields({NUT: perturbed}),
                EquationStage.AFTER_PRESSURE,
                _DT,
                SolvePass(final=True),
            )
            return solved.fields[b].data

        value = result.fields[b].data
        torch.testing.assert_close(value, scalar(0.0))
        (gradient,) = torch.autograd.grad(value.sum(), nut.data)
        h = 1e-6
        difference = (scalar(h) - scalar(-h)).sum() / (2 * h)
        assert difference.abs() > 1e-8
        torch.testing.assert_close(
            gradient.sum(), difference, rtol=1e-5, atol=1e-8
        )

    def test_histories_and_solver_info_follow_equation_order(
        self, tmp_path: Path
    ) -> None:
        """Both q and r use psi as diffusivity before its declaration."""
        data = _equations_only(tmp_path)
        sim = data["simulator"]
        psi, q = sim["equations"]
        sim["equations"] = [q, {**q, "name": "r", "field": "r"}, psi]
        sim["conditions"]["r"] = copy.deepcopy(sim["conditions"]["q"])
        solvers = sim["fvSolution"]["solvers"]
        solvers["r"] = copy.deepcopy(solvers["q"])
        sim["post_processing"] = {"solverInfo": {}}

        runner = Runner.from_config(GridfoamConfig.model_validate(data))
        case = runner.prepare()
        expected = ["q", "r", "psi"]
        assert list(case.state.history.memories) == expected

        runner.run(case)
        with (tmp_path / "solver_info.csv").open(encoding="utf-8") as stream:
            header = next(csv.reader(stream))
        assert [column for column in header if column.endswith("_solver")] == [
            f"{name}_solver" for name in expected
        ]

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
                rtol=_RTOL,
                atol=1e-12,
                msg=name,
            )
