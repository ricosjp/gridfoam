"""User code plugged into ``Runner.prepare`` before model assembly."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import final, override

import pytest
import torch

from gridfoam.algorithm import IFlowAlgorithm, Pimple, Piso, Simple
from gridfoam.algorithm.coupling.interfaces import ICoupledStage
from gridfoam.algorithm.coupling.predictor import TurbulentViscosity
from gridfoam.boundary.conditions.basic import DirichletBC, ZeroGradientBC
from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolvePass, SolverContext, TimeLevel
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import GridfoamConfig, load_config
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.meta.field_names import VELOCITY, FieldName, field_name
from gridfoam.physics.turbulence.interfaces import ITurbulenceModel
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.runner.physics_modules import (
    FieldRequirement,
    IPhysicsModule,
    ModuleSetup,
)
from gridfoam.runner.runner import Runner
from gridfoam.runner.simulation import Simulation
from gridfoam.runner.state import CaseState

type CaseFactory = Callable[..., GridfoamConfig]

_TRACER = field_name("tracer")
_PASS = SolvePass()
_STEADY = TimeLevel()


@final
class _Module(IPhysicsModule):
    """Module that only declares ``required`` and a history of ``tracer``."""

    def __init__(self, required: Mapping[FieldName, FieldRequirement]) -> None:
        self.required = dict(required)
        self.initialised = False

    @override
    def fields(self) -> Mapping[FieldName, FieldRequirement]:
        return self.required

    @override
    def memory_fields(self) -> tuple[FieldName, ...]:
        return (_TRACER,)

    @override
    def reported_fields(self) -> tuple[FieldName, ...]:
        return ()

    @override
    def initialise(self, state: CaseState, setup: ModuleSetup) -> CaseState:
        self.initialised = True
        return state

    @override
    def coupled_stages(
        self, context: SolverContext
    ) -> tuple[ICoupledStage, ...]:
        return ()


_POISSON = (
    Path(__file__).parents[3] / "examples/extending/custom_equation/case.yaml"
)


@final
class _Model(ITurbulenceModel):
    """Model that is only swapped in, never run."""

    @override
    def momentum_viscosity(
        self, state: TurbulenceState, velocity: CellField, phi: FaceField
    ) -> TurbulenceState:
        return state

    @override
    def correct(
        self,
        velocity: CellField,
        phi: FaceField,
        state: TurbulenceState,
        solve_pass: SolvePass = _PASS,
        time: TimeLevel = _STEADY,
    ) -> TurbulenceState:
        return state


class TestNumerics:
    def test_user_module_is_initialised_with_a_history(
        self, flow_case: CaseFactory
    ) -> None:
        module = _Module({})
        case = Runner.from_config(flow_case()).prepare(modules=(module,))
        assert case.modules[-1] is module
        assert module.initialised
        assert _TRACER in case.state.history.memories

    def test_user_module_requirements_are_checked(
        self, flow_case: CaseFactory
    ) -> None:
        module = _Module({_TRACER: FieldRequirement(shape=())})
        with pytest.raises(ValueError, match="conditions must include tracer"):
            Runner.from_config(flow_case()).prepare(modules=(module,))

    def test_scheme_and_solution_replace_the_configured_ones(
        self, flow_case: CaseFactory
    ) -> None:
        runner = Runner.from_config(flow_case())
        sim = runner.config.simulator
        scheme = FvDiscretization(sim.fv_schemes)
        solution = SolverProvider(sim.fv_solution)
        case = runner.prepare(scheme=scheme, solution=solution)
        assert case.scheme is scheme
        assert case.solution is solution


class TestErrorHandling:
    def test_boundary_override_value_must_fit_the_grid(
        self, flow_case: CaseFactory
    ) -> None:
        """A per-face value of another grid is rejected, not mis-indexed."""
        inlet = DirichletBC(torch.zeros(1000, 3, dtype=torch.float64))
        with pytest.raises(ValueError, match="does not match") as info:
            Runner.from_config(flow_case()).prepare(
                boundary_conditions={
                    VELOCITY: {DomainBoundaryPatch.X_MINUS: inlet}
                }
            )
        assert "LocalBoundaryCondition" in "".join(info.value.__notes__)

    def test_boundary_override_names_a_known_patch(
        self, flow_case: CaseFactory
    ) -> None:
        inlet = ZeroGradientBC()
        with pytest.raises(ValueError, match="unknown patches"):
            Runner.from_config(flow_case()).prepare(
                boundary_conditions={VELOCITY: {"nowhere": inlet}}
            )

    def test_equations_only_case_takes_no_algorithm(self) -> None:
        def factory(case: Simulation) -> IFlowAlgorithm:
            raise AssertionError("not called")

        runner = Runner.from_config(load_config(_POISSON))
        with pytest.raises(ValueError, match="no flow algorithm"):
            runner.prepare(algorithm_factory=factory)


class TestAlgorithmTurbulence:
    @pytest.mark.parametrize("algorithm", ["SIMPLE", "PISO", "PIMPLE"])
    def test_with_turbulence_swaps_viscosity_and_model(
        self, flow_case: CaseFactory, algorithm: str
    ) -> None:
        """Both turbulence slots change; every other stage is kept."""
        options = (
            {}
            if algorithm == "SIMPLE"
            else {"algorithm": algorithm, "end_time": 0.1, "delta_t": 0.1}
        )
        case = Runner.from_config(flow_case(**options)).prepare()
        configured = case.algorithm
        assert isinstance(configured, Simple | Piso | Pimple)
        model = _Model()
        swapped = configured.with_turbulence(model)
        assert type(swapped) is type(configured)
        assert swapped.iteration.turbulence is model
        viscosity = swapped.iteration.viscosity
        assert isinstance(viscosity, TurbulentViscosity)
        assert viscosity.turbulence_model is model
        assert swapped.iteration.pressure is configured.iteration.pressure
        assert swapped.iteration.predictor is configured.iteration.predictor
