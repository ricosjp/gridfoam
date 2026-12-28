"""Simulation: user code plugged in at creation, and one step of the case.

``Runner.prepare`` forwards its keyword arguments to
``Simulation.create``, so the hooks are exercised through ``prepare``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, final, override
from unittest.mock import Mock

import pytest
import torch
from tests.helpers.cases import build_flow_case

from gridfoam.algorithm import IFlowAlgorithm
from gridfoam.algorithm.coupling.interfaces import IBodyForce
from gridfoam.boundary.conditions.basic import DirichletBC
from gridfoam.equation.context import SolverContext
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import load_config
from gridfoam.meta.enums import DomainBoundaryPatch, MeshMotion
from gridfoam.meta.field_names import (
    PHI,
    PRESSURE,
    VELOCITY,
    FieldName,
    field_name,
)
from gridfoam.runner import Runner, Simulation, SimulationState, StepResult
from gridfoam.runner.fields import BoundaryOverrides
from gridfoam.runner.physics_modules import (
    FieldRequirement,
    IPhysicsModule,
    ModuleContributions,
    ModuleSetup,
)

_TRACER = field_name("tracer")
_POISSON = (
    Path(__file__).parents[3] / "examples/extending/custom_equation/case.yaml"
)


@final
class _Module(IPhysicsModule):
    """Module that only declares ``required``."""

    def __init__(self, required: Mapping[FieldName, FieldRequirement]) -> None:
        self.required = dict(required)
        self.initialized = False
        self.setups: list[ModuleSetup] = []
        self.additions = ModuleContributions()

    @override
    def fields(self) -> Mapping[FieldName, FieldRequirement]:
        return self.required

    @override
    def initialize(
        self, state: SimulationState, setup: ModuleSetup
    ) -> SimulationState:
        self.initialized = True
        self.setups.append(setup)
        return state

    @override
    def contributions(self, context: SolverContext) -> ModuleContributions:
        return self.additions


class TestNumerics:
    """Hooks replace configured parts; one step updates the case."""

    def test_scheme_and_solution_replace_the_configured_ones(
        self, tmp_path: Path
    ) -> None:
        runner = Runner.from_config(build_flow_case(tmp_path))
        sim = runner.config.simulator
        scheme = FvDiscretization(sim.fv_schemes)
        solution = SolverProvider(sim.fv_solution)
        case = runner.prepare(scheme=scheme, solution=solution)
        assert case.scheme is scheme
        assert case.solution is solution

    def test_user_module_runs_last_and_gets_a_history(
        self, tmp_path: Path
    ) -> None:
        module = _Module({_TRACER: FieldRequirement(memory=True)})
        case = Runner.from_config(build_flow_case(tmp_path)).prepare(
            modules=(module,)
        )
        assert case.modules[-1] is module
        assert module.initialized
        assert _TRACER in case.state.history.memories

    def test_equations_only_initializes_modules_on_each_grid(self) -> None:
        config = load_config(_POISSON)
        mesh = config.fluxel.model_copy(update={"motion": MeshMotion.DYNAMIC})
        module = _Module({})
        runner = Runner.from_config(config.model_copy(update={"fluxel": mesh}))
        case = runner.prepare(modules=(module,))
        original = case.mesh.grid
        assert [s.grid for s in module.setups] == [original]
        rebuilt = case.remesh()
        assert [s.grid for s in module.setups] == [original, rebuilt]
        assert case.algorithm is None

    def test_boundary_override_is_attached_at_startup(
        self, tmp_path: Path
    ) -> None:
        """The override replaces only its patch; remeshing is in test_remesh."""
        inlet = DirichletBC(torch.tensor([0.5, 0.0, 0.0], dtype=torch.float64))
        overrides: BoundaryOverrides = {
            VELOCITY: {DomainBoundaryPatch.X_MINUS: inlet}
        }
        case = Runner.from_config(build_flow_case(tmp_path)).prepare(
            boundary_conditions=overrides
        )
        boundary = case.fields[VELOCITY].boundary
        assert boundary is not None
        assert boundary.patches[DomainBoundaryPatch.X_MINUS] is inlet
        assert case.boundary_conditions == overrides

    @pytest.mark.parametrize(
        ("options", "dt", "steady"),
        [
            pytest.param({}, 1.0, True, id="simple"),
            pytest.param(
                {"algorithm": "PISO", "end_time": 0.1, "delta_t": 0.1},
                0.1,
                False,
                id="piso",
            ),
            pytest.param(
                {"algorithm": "PIMPLE", "end_time": 0.1, "delta_t": 0.1},
                0.1,
                False,
                id="pimple",
            ),
        ],
    )
    def test_step_returns_finite_state_at_requested_time(
        self,
        tmp_path: Path,
        options: dict[str, Any],
        dt: float,
        steady: bool,
    ) -> None:
        case = Runner.from_config(
            build_flow_case(tmp_path, **options)
        ).prepare()
        assert case.steady is steady
        state = case.step(1, dt, dt, dt)
        assert (state.index, state.time, state.delta_t) == (1, dt, dt)
        for tensor in (
            state.velocity.data,
            state.pressure.data,
            state.phi.single,
        ):
            assert torch.isfinite(tensor).all()
        assert state.velocity.data.shape == (case.mesh.grid.num_cells, 3)

    def test_step_reports_fields_of_updated_state(self, tmp_path: Path) -> None:
        """The case keeps the new state and returns the completed step."""
        case = Runner.from_config(build_flow_case(tmp_path)).prepare()
        initial = case.state
        result = case.step(1, 1.0, 1.0, 1.0)
        assert isinstance(case.state, SimulationState)
        assert case.state is not initial
        assert isinstance(result, StepResult)
        assert case.fields[VELOCITY] is result.velocity
        assert case.fields[PRESSURE] is result.pressure
        assert case.fluxes[PHI] is result.phi

    def test_step_records_converged_velocity_and_pressure_solves(
        self, tmp_path: Path
    ) -> None:
        case = Runner.from_config(build_flow_case(tmp_path)).prepare()
        state = case.step(1, 1.0, 1.0, 1.0)
        names = [record.name for record in state.records]
        assert names == [VELOCITY, PRESSURE]
        assert all(record.performance.converged for record in state.records)


class TestErrorHandling:
    """Hooks that do not fit the case are rejected at creation."""

    def test_user_module_with_unmet_field_requirement_is_rejected(
        self, tmp_path: Path
    ) -> None:
        """The shared check is ``validate_modules``; this is its caller."""
        module = _Module({_TRACER: FieldRequirement(shape=())})
        with pytest.raises(ValueError, match="conditions must include tracer"):
            Runner.from_config(build_flow_case(tmp_path)).prepare(
                modules=(module,)
            )

    def test_equations_only_rejects_flow_contributions(self) -> None:
        module = _Module({})
        module.additions = ModuleContributions(forces=(Mock(spec=IBodyForce),))
        runner = Runner.from_config(load_config(_POISSON))
        with pytest.raises(ValueError, match="requires a flow algorithm"):
            runner.prepare(modules=(module,))
        assert not module.initialized

    def test_algorithm_factory_for_equations_only_case_is_rejected(
        self,
    ) -> None:
        def factory(case: Simulation) -> IFlowAlgorithm:
            raise AssertionError("not called")

        runner = Runner.from_config(load_config(_POISSON))
        with pytest.raises(ValueError, match="no flow algorithm"):
            runner.prepare(algorithm_factory=factory)

    def test_local_euler_override_needs_local_time_steps(
        self, tmp_path: Path
    ) -> None:
        runner = Runner.from_config(build_flow_case(tmp_path, algorithm="PISO"))
        local = build_flow_case(tmp_path, algorithm="PISO", ddt="localEuler")
        with pytest.raises(ValueError, match="conditions must include rDeltaT"):
            runner.prepare(scheme=FvDiscretization(local.simulator.fv_schemes))

    def test_missing_solver_in_override_is_detected_before_step(
        self, tmp_path: Path
    ) -> None:
        config = build_flow_case(tmp_path)
        empty = config.simulator.fv_solution.model_copy(update={"solvers": {}})
        with pytest.raises(KeyError, match="solver configuration for 'U'"):
            Runner.from_config(config).prepare(solution=SolverProvider(empty))
