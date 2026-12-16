"""start_models and rebuild_models on a slip channel and a heated cavity."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import final, override

import pytest
import torch
from tests.helpers.cases import build_flow_case, load_asset

from gridfoam.algorithm import Simple
from gridfoam.algorithm.coupling.corrector import PressureCorrector
from gridfoam.algorithm.coupling.energy import (
    BoussinesqBuoyancy,
    BoussinesqEnergy,
)
from gridfoam.algorithm.coupling.interfaces import IBodyForce, ICoupledStage
from gridfoam.algorithm.coupling.predictor import MomentumPredictor
from gridfoam.boundary.correct import correct_boundary
from gridfoam.equation.context import SolverContext
from gridfoam.fv.operators.div import gauss_div
from gridfoam.meta.config import (
    BoussinesqConfig,
    GridfoamConfig,
    PotentialFlowConfig,
)
from gridfoam.meta.field_names import (
    INCIDENT_RADIATION,
    PHI,
    PRESSURE,
    VELOCITY,
    VELOCITY_POTENTIAL,
    FieldName,
)
from gridfoam.runner._initialize import rebuild_models, start_models
from gridfoam.runner.fields import create_fields
from gridfoam.runner.mesh import CaseMesh
from gridfoam.runner.physics_modules.interfaces import (
    FieldRequirement,
    IPhysicsModule,
    ModuleSetup,
)
from gridfoam.runner.simulation import Simulation
from gridfoam.runner.state import CaseState


def _with_potential(config: GridfoamConfig) -> GridfoamConfig:
    """Copy of ``config`` that seeds the flow with a potential solve."""
    solution = config.simulator.fv_solution
    solvers = {**solution.solvers, VELOCITY_POTENTIAL: solution.solvers["p"]}
    solution = solution.model_copy(
        update={
            "solvers": solvers,
            "potential_flow": PotentialFlowConfig(),
        }
    )
    simulator = config.simulator.model_copy(update={"fv_solution": solution})
    return config.model_copy(update={"simulator": simulator})


def _fresh_case(config: GridfoamConfig) -> Simulation:
    """Case whose models have not been assembled yet."""
    mesh = CaseMesh.from_config(config)
    fields = create_fields(mesh.grid, config.simulator.conditions)
    return Simulation.create(config, mesh, fields)


def _perturb_velocity(case: Simulation) -> None:
    velocity = case.fields[VELOCITY]
    x = velocity.grid.cell_centers
    bump = 0.3 * torch.sin(3.0 * x[:, 0]) * torch.cos(2.0 * x[:, 1])
    data = velocity.data.clone()
    data[:, 0] += bump
    data[:, 1] += 0.5 * bump
    case.state = case.state.with_fields(
        {VELOCITY: correct_boundary(velocity.with_data(data))}
    )


class TestNumerics:
    """Flux, algorithm and turbulence state are built from the fields."""

    def test_uniform_start_gives_solenoidal_flux_and_models(
        self, tmp_path: Path
    ) -> None:
        """U and phi are finite, the uniform flux is divergence free, and
        the algorithm and turbulence state are built."""
        case = _fresh_case(build_flow_case(tmp_path))
        case = rebuild_models(case)
        assert torch.isfinite(case.fields[VELOCITY].data).all()
        phi = case.fluxes[PHI]
        assert torch.isfinite(phi.single).all()
        divergence = gauss_div(phi.grid, phi)
        assert divergence.abs().max() < 1e-12
        assert case.pressure_name == PRESSURE
        assert isinstance(case.algorithm, Simple)
        assert case.state.turbulence_state is not None

    def test_non_solenoidal_start_gives_divergent_flux(
        self, tmp_path: Path
    ) -> None:
        """A start that is not solenoidal gives a flux with divergence."""
        case = _fresh_case(build_flow_case(tmp_path))
        _perturb_velocity(case)
        case = rebuild_models(case)
        phi = case.fluxes[PHI]
        assert gauss_div(phi.grid, phi).abs().max() > 1e-2

    def test_potential_flow_makes_perturbed_start_solenoidal(
        self, tmp_path: Path
    ) -> None:
        """``start_models`` replaces a perturbed U by an irrotational one.

        The internal velocity is zeroed and rebuilt from ``grad(Phi)``, so
        the flux becomes solenoidal. The evaluated boundary values of the
        perturbed start are kept, so the result is close to, but not
        exactly, the uniform inflow.
        """
        case = _fresh_case(_with_potential(build_flow_case(tmp_path)))
        _perturb_velocity(case)
        start = case.fields[VELOCITY].data.clone()
        case = start_models(case)
        velocity = case.fields[VELOCITY].data
        phi = case.fluxes[PHI]
        assert gauss_div(phi.grid, phi).abs().max() < 1e-8
        assert VELOCITY_POTENTIAL in case.fields
        assert not torch.allclose(velocity, start, atol=1e-3)
        assert (velocity[:, 0] - 1.0).abs().max() < 0.1

    def test_rebuild_keeps_the_transferred_velocity(
        self, tmp_path: Path
    ) -> None:
        """``rebuild_models`` does not run a configured potential solve.

        A remesh relies on this: it keeps the transferred solution.
        """
        case = _fresh_case(_with_potential(build_flow_case(tmp_path)))
        _perturb_velocity(case)
        start = case.fields[VELOCITY].data.clone()
        case = rebuild_models(case)
        torch.testing.assert_close(case.fields[VELOCITY].data, start)
        assert VELOCITY_POTENTIAL not in case.fields


@final
class _Buoyant(IPhysicsModule):
    """Module that only declares a second Boussinesq body force."""

    def __init__(self, heat: BoussinesqConfig) -> None:
        self.heat = heat

    @override
    def fields(self) -> Mapping[FieldName, FieldRequirement]:
        return {}

    @override
    def memory_fields(self) -> tuple[FieldName, ...]:
        return ()

    @override
    def reported_fields(self) -> tuple[FieldName, ...]:
        return ()

    @override
    def initialize(self, state: CaseState, setup: ModuleSetup) -> CaseState:
        return state

    @override
    def coupled_stages(
        self, context: SolverContext
    ) -> tuple[ICoupledStage, ...]:
        return ()

    @override
    def body_forces(self, context: SolverContext) -> tuple[IBodyForce, ...]:
        return (BoussinesqBuoyancy(context, self.heat),)


class TestHeatAssembly:
    """Heat reaches the flow algorithm only through ``HeatModule``."""

    @pytest.mark.parametrize(
        ("properties", "radiation"),
        [({}, False), ({"radiation": {"model": "P1"}}, True)],
        ids=["radiation-off", "radiation-on"],
    )
    def test_heat_module_supplies_stage_and_buoyancy(
        self, properties: dict[str, object], radiation: bool
    ) -> None:
        """One force reaches predictor and corrector; radiation is kept."""
        config = load_asset("heat/simple_boussinesq.yaml", **properties)
        if radiation:
            config = _with_radiation_solver(config)
        case = start_models(_fresh_case(config))
        assert isinstance(case.algorithm, Simple)
        iteration = case.algorithm.iteration
        assert isinstance(iteration.predictor, MomentumPredictor)
        assert isinstance(iteration.pressure, PressureCorrector)
        (force,) = iteration.predictor.body_forces
        assert isinstance(force, BoussinesqBuoyancy)
        assert iteration.pressure.body_forces == (force,)
        (stage,) = iteration.coupled
        assert isinstance(stage, BoussinesqEnergy)
        assert (stage.radiation is not None) is radiation

    def test_forces_of_every_module_reach_predictor_and_corrector(
        self,
    ) -> None:
        """A user module's force follows the heat module's, in order."""
        config = load_asset("heat/simple_boussinesq.yaml")
        heat = config.simulator.flow_properties.boussinesq
        assert heat is not None
        mesh = CaseMesh.from_config(config)
        fields = create_fields(mesh.grid, config.simulator.conditions)
        case = Simulation.create(
            config, mesh, fields, modules=(_Buoyant(heat),)
        )
        case = start_models(case)
        assert isinstance(case.algorithm, Simple)
        iteration = case.algorithm.iteration
        assert isinstance(iteration.predictor, MomentumPredictor)
        assert isinstance(iteration.pressure, PressureCorrector)
        forces = iteration.predictor.body_forces
        assert len(forces) == 2
        assert all(isinstance(f, BoussinesqBuoyancy) for f in forces)
        assert iteration.pressure.body_forces == forces


def _with_radiation_solver(config: GridfoamConfig) -> GridfoamConfig:
    """Copy of ``config`` with a linear solver for ``G``."""
    solution = config.simulator.fv_solution
    solvers = {**solution.solvers, INCIDENT_RADIATION: solution.solvers["T"]}
    solution = solution.model_copy(update={"solvers": solvers})
    simulator = config.simulator.model_copy(update={"fv_solution": solution})
    return config.model_copy(update={"simulator": simulator})
