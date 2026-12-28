"""Check each user scalar against its stage's flux and diffusivity."""

from __future__ import annotations

import copy
import csv
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from tests.helpers.cases import ASSETS
from tests.helpers.convergence import assert_refinement
from tests.helpers.time_stepping import (
    DELTA_T,
    OFF_CENTER,
    STEPS,
    converge_solvers,
    crank_nicolson_rate,
)

from gridfoam.equation.context import SolvePass
from gridfoam.linalg.performance import SolveRecords
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.enums import EquationStage
from gridfoam.meta.field_names import NUT, PHI, FieldName, K
from gridfoam.runner._equations import UserEquations
from gridfoam.runner.runner import Runner
from gridfoam.runner.state import SimulationState

_POISSON = (
    Path(__file__).parents[3] / "examples/extending/custom_equation/case.yaml"
)
_STAGES = {
    "a": "beforeMomentum",
    "b": "afterPressure",
    "c": "afterTurbulence",
}


def _case(tmp_path: Path, *, transient: bool) -> dict[str, Any]:
    """k-epsilon channel with one scalar per stage."""
    data = yaml.safe_load(
        (ASSETS / "ras" / "simple_k_epsilon.yaml").read_text()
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
        sim["control"]["deltaT"] = DELTA_T
        sim["control"]["endTime"] = DELTA_T * STEPS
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
    return converge_solvers(data)


def _equations_only(tmp_path: Path) -> dict[str, Any]:
    """Two transient scalars without flow, one Crank-Nicolson."""
    data = yaml.safe_load(_POISSON.read_text())
    data["fluxel"]["root_resolution"] = [6, 6, 1]
    sim = data["simulator"]
    sim["control"]["deltaT"] = DELTA_T
    sim["control"]["endTime"] = DELTA_T * STEPS
    sim["control"]["output"]["output_dir"] = str(tmp_path)
    sim["control"]["output"]["export_field_names"] = ["psi", "q"]
    sim["fvSchemes"]["ddtSchemes"] = {
        "default": "Euler",
        "ddt(psi)": f"CrankNicolson {OFF_CENTER}",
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
    return converge_solvers(data)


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
        views: dict[EquationStage, SimulationState] = {}

        def observe(
            _equations: UserEquations,
            state: SimulationState,
            stage: EquationStage,
            dt: float,
            solve_pass: SolvePass | None = None,
        ) -> tuple[SimulationState, SolveRecords]:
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
        result = case.step(1, DELTA_T, DELTA_T, DELTA_T)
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
                DELTA_T,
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
        "transient", [False, True], ids=["simple", "pimple"]
    )
    def test_each_stage_balances_scalar_transport(
        self, tmp_path: Path, transient: bool
    ) -> None:
        """Use the flux and nut available at each stage."""
        data = _case(tmp_path, transient=transient)
        case = Runner.from_config(GridfoamConfig.model_validate(data)).prepare()
        fvm = case.scheme.fvm
        for i in range(1, STEPS + 1):
            start = case.state
            end = case.step(i, i * DELTA_T, DELTA_T, DELTA_T)
            # Only the final outer pass updates turbulence in this case.
            stages = (
                ("a", start.fluxes[PHI], start.fields[NUT]),
                ("b", end.phi, start.fields[NUT]),
                ("c", end.phi, end.fields[NUT]),
            )
            for label, flux, nut in stages:
                name = FieldName(label)
                scalar = end.fields[name]
                transport = fvm.div(flux, scalar) - fvm.laplacian(nut, scalar)
                rate = (
                    transport.residual(scalar.data) / scalar.grid.cell_volumes
                )
                expected = (
                    (scalar.data - start.fields[name].data) / DELTA_T
                    if transient
                    else torch.zeros_like(rate)
                )
                torch.testing.assert_close(rate, expected, rtol=1e-8, atol=1e-9)

    def test_centered_time_integration_is_at_least_second_order(
        self, tmp_path: Path
    ) -> None:
        """Compare with exact sine-mode decay on a fixed mesh."""
        data = _equations_only(tmp_path)
        sim = data["simulator"]
        sim["fvSchemes"]["ddtSchemes"]["ddt(psi)"] = "CrankNicolson 1"
        sim["equations"][0]["source"] = 0.0
        n = data["fluxel"]["root_resolution"][0]
        # Discrete decay rate of sin(pi x) sin(pi y) on the unit square.
        decay = 8.0 * 0.2 * n**2 * math.sin(math.pi / (2 * n)) ** 2
        duration = 0.1
        psi = FieldName("psi")
        errors = []
        for steps in (8, 16):
            dt = duration / steps
            sim["control"].update(deltaT=dt, endTime=duration)
            case = Runner.from_config(
                GridfoamConfig.model_validate(data)
            ).prepare()
            field = case.fields[psi]
            xy = field.grid.cell_centers[:, :2]
            mode = torch.sin(math.pi * xy).prod(dim=1)
            # Unit wall values leave the constant background unchanged.
            case.state = case.state.with_fields(
                {psi: field.with_data(1.0 + mode)}
            )
            for i in range(1, steps + 1):
                case.step(i, i * dt, dt, dt)
            exact = 1.0 + math.exp(-decay * duration) * mode
            errors.append(float((case.fields[psi].data - exact).abs().max()))
        assert_refinement(
            errors[0], errors[1], min_reduction=2**1.9, max_error=1e-3
        )

    def test_chained_equations_use_current_diffusivity(
        self, tmp_path: Path
    ) -> None:
        """psi uses Crank-Nicolson. q uses Euler and the newly solved psi."""
        data = _equations_only(tmp_path)
        case = Runner.from_config(GridfoamConfig.model_validate(data)).prepare()
        psi, q = FieldName("psi"), FieldName("q")
        samples = [case.fields[psi].data]
        fvm = case.scheme.fvm
        for i in range(1, STEPS + 1):
            before = case.fields[q].data
            result = case.step(i, i * DELTA_T, DELTA_T, DELTA_T)
            diffusivity = result.fields[psi]
            scalar = result.fields[q]
            samples.append(diffusivity.data)
            volume = scalar.grid.cell_volumes
            # The spatial residual is minus the integrated Laplacian.
            psi_rate = (
                1.0
                - fvm.laplacian(0.2, diffusivity).residual(diffusivity.data)
                / volume
            )
            q_rate = (
                2.0
                - fvm.laplacian(diffusivity, scalar).residual(scalar.data)
                / volume
            )
            torch.testing.assert_close(psi_rate, crank_nicolson_rate(samples))
            torch.testing.assert_close(q_rate, (scalar.data - before) / DELTA_T)
