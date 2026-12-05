"""Replayable laminar SIMPLE on a small lid-driven cavity."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, override

import pytest
import torch
from tests.helpers.grids import make_grid

from gridfoam.adjoint import (
    FixedPointAdjoint,
    IterationControl,
    SimpleInputs,
    TensorState,
)
from gridfoam.algorithm import AlgorithmResult, Simple
from gridfoam.algorithm.interfaces import IFlowAlgorithm
from gridfoam.fv.operators.div import gauss_div
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import FvSolutionConfig
from gridfoam.post.regions import BoxRegion, region_mean

if TYPE_CHECKING:
    from tests.unit.adjoint.conftest import Cavity

DTYPE = torch.float64
TIGHT = IterationControl(max_iterations=1000, atol=1e-11, rtol=1e-10)


def _parameters(
    nu: float = 0.1, lid: float = 1.0, *, grad: bool = False
) -> TensorState:
    return (
        torch.tensor(nu, dtype=DTYPE, requires_grad=grad),
        torch.tensor(lid, dtype=DTYPE, requires_grad=grad),
    )


class _OtherAlgorithm(IFlowAlgorithm):
    @override
    def step(self, *args: object, **kwargs: object) -> AlgorithmResult:
        raise AssertionError("not called")


def _upper_mean(
    cavity: Cavity, state: TensorState, params: TensorState
) -> torch.Tensor:
    problem = cavity.problem()
    flow = problem.reconstruct(state, params)
    selection = BoxRegion((0, 0.5, 0), (1, 1, 0.1)).select(cavity.grid)
    return region_mean(flow.velocity, selection, component=0)


def _solve_mean(cavity: Cavity, nu: float, lid: float) -> float:
    params = _parameters(nu, lid)
    method = FixedPointAdjoint(forward=TIGHT, backward=TIGHT)
    state = method.solve(cavity.problem(), params).state
    return float(_upper_mean(cavity, state, params))


class TestErrorHandling:
    """Unsupported algorithms and inconsistent bindings are rejected."""

    def test_requires_a_simple_algorithm(self, cavity: Cavity) -> None:
        def setup(parameters: TensorState) -> SimpleInputs:
            bound = cavity.inputs(parameters)
            return dataclasses.replace(bound, algorithm=_OtherAlgorithm())

        with pytest.raises(TypeError, match="requires a Simple"):
            cavity.problem(setup).initial_state(_parameters())

    @pytest.mark.untyped_input
    def test_turbulence_is_not_supported(self, cavity: Cavity) -> None:
        def setup(parameters: TensorState) -> SimpleInputs:
            bound = cavity.inputs(parameters)
            assert isinstance(bound.algorithm, Simple)
            iteration = dataclasses.replace(
                bound.algorithm.iteration,
                turbulence=object(),  # type: ignore[arg-type]
            )
            return dataclasses.replace(
                bound,
                algorithm=Simple(iteration, bound.algorithm.config),
            )

        with pytest.raises(NotImplementedError, match="model-free laminar"):
            cavity.problem(setup).initial_state(_parameters())

    @pytest.mark.untyped_input
    def test_coupled_stages_are_not_supported(self, cavity: Cavity) -> None:
        def setup(parameters: TensorState) -> SimpleInputs:
            bound = cavity.inputs(parameters)
            assert isinstance(bound.algorithm, Simple)
            iteration = dataclasses.replace(
                bound.algorithm.iteration,
                coupled=(object(),),  # type: ignore[arg-type]
            )
            return dataclasses.replace(
                bound,
                algorithm=Simple(iteration, bound.algorithm.config),
            )

        with pytest.raises(NotImplementedError, match="model-free laminar"):
            cavity.problem(setup).initial_state(_parameters())

    def test_setup_must_keep_the_grid(self, cavity: Cavity) -> None:
        other = type(cavity)(
            make_grid(),
            cavity.schemes,
            cavity.solution,
            cavity.config,
        )

        def setup(parameters: TensorState) -> SimpleInputs:
            return other.inputs(parameters)

        with pytest.raises(ValueError, match="fixed grid"):
            cavity.problem(setup).initial_state(_parameters())

    def test_viscosity_must_share_the_grid(self, cavity: Cavity) -> None:
        other = type(cavity)(
            make_grid(),
            cavity.schemes,
            cavity.solution,
            cavity.config,
        )

        def setup(parameters: TensorState) -> SimpleInputs:
            bound = cavity.inputs(parameters)
            return dataclasses.replace(
                bound, nu_eff=other.viscosity(parameters[0])
            )

        with pytest.raises(ValueError, match="share one grid"):
            cavity.problem(setup).initial_state(_parameters())

    def test_unconverged_linear_solve_is_reported(self, cavity: Cavity) -> None:
        solution = SolverProvider(
            FvSolutionConfig.model_validate(
                {
                    "solvers": {
                        name: {
                            "solver": "PBiCGStab",
                            "tolerance": 1e-14,
                            "relTol": 0,
                            "maxIter": 1,
                        }
                        for name in ("U", "p")
                    },
                    "relaxationFactors": {
                        "equations": {"U": 0.7},
                        "fields": {"p": 0.3},
                    },
                }
            )
        )
        starved = dataclasses.replace(cavity, solution=solution)
        problem = starved.problem()
        params = _parameters()
        with pytest.raises(RuntimeError, match="did not converge"):
            problem.step(problem.initial_state(params), params)


class TestNumerics:
    """Single SIMPLE steps and the converged cavity with its sensitivities."""

    def test_initial_state_is_the_packed_template(self, cavity: Cavity) -> None:
        state = cavity.problem().initial_state(_parameters(lid=2.0))
        expected = cavity.flow_state(2.0).tensors()
        assert len(state) == len(expected)
        for got, want in zip(state, expected, strict=True):
            torch.testing.assert_close(got, want)

    def test_step_preserves_the_layout(self, cavity: Cavity) -> None:
        problem = cavity.problem()
        params = _parameters()
        initial = problem.initial_state(params)
        updated = problem.step(initial, params)
        assert len(updated) == len(initial)
        for before, after in zip(initial, updated, strict=True):
            assert before.shape == after.shape
            assert before.dtype == after.dtype

    def test_step_does_not_modify_its_input(self, cavity: Cavity) -> None:
        problem = cavity.problem()
        params = _parameters()
        initial = problem.initial_state(params)
        snapshot = tuple(value.clone() for value in initial)
        problem.step(initial, params)
        for before, after in zip(snapshot, initial, strict=True):
            torch.testing.assert_close(after, before)

    def test_step_is_repeatable(self, cavity: Cavity) -> None:
        problem = cavity.problem()
        params = _parameters()
        initial = problem.initial_state(params)
        first = problem.step(initial, params)
        second = problem.step(initial, params)
        for a, b in zip(first, second, strict=True):
            torch.testing.assert_close(a, b)

    def test_single_step_lid_drives_the_top_row_forward(
        self, cavity: Cavity
    ) -> None:
        problem = cavity.problem()
        params = _parameters(lid=1.0)
        state = problem.step(problem.initial_state(params), params)
        velocity = problem.reconstruct(state, params).velocity
        top = cavity.grid.cell_centers[:, 1] > 0.75
        assert bool((velocity.data[top, 0] > 0.0).all())

    def test_single_step_still_lid_leaves_the_fluid_at_rest(
        self, cavity: Cavity
    ) -> None:
        problem = cavity.problem()
        params = _parameters(lid=0.0)
        state = problem.step(problem.initial_state(params), params)
        velocity = problem.reconstruct(state, params).velocity
        torch.testing.assert_close(
            velocity.data, torch.zeros_like(velocity.data), atol=1e-12, rtol=0
        )

    def test_scalar_viscosity_is_accepted(self, cavity: Cavity) -> None:
        def setup(parameters: TensorState) -> SimpleInputs:
            bound = cavity.inputs(parameters)
            return dataclasses.replace(bound, nu_eff=0.1)

        problem = cavity.problem(setup)
        params = _parameters()
        reference = cavity.problem()
        got = problem.step(problem.initial_state(params), params)
        want = reference.step(reference.initial_state(params), params)
        torch.testing.assert_close(got[0], want[0], rtol=1e-8, atol=1e-10)

    def test_reconstruct_unpacks_the_state(self, cavity: Cavity) -> None:
        problem = cavity.problem()
        params = _parameters()
        state = problem.step(problem.initial_state(params), params)
        flow = problem.reconstruct(state, params)
        torch.testing.assert_close(flow.velocity.data, state[0])
        torch.testing.assert_close(flow.pressure.data, state[7])
        torch.testing.assert_close(flow.phi.pack(), state[-1])

    def test_fixed_point_converges_to_a_steady_state(
        self, cavity: Cavity
    ) -> None:
        problem = cavity.problem()
        params = _parameters()
        result = FixedPointAdjoint(forward=TIGHT, backward=TIGHT).solve(
            problem, params
        )
        assert result.diagnostics.forward.converged
        again = problem.step(result.state, params)
        for before, after in zip(result.state, again, strict=True):
            torch.testing.assert_close(after, before, rtol=1e-8, atol=1e-9)

    def test_converged_flux_is_divergence_free(self, cavity: Cavity) -> None:
        problem = cavity.problem()
        params = _parameters()
        state = (
            FixedPointAdjoint(forward=TIGHT, backward=TIGHT)
            .solve(problem, params)
            .state
        )
        phi = problem.reconstruct(state, params).phi
        divergence = gauss_div(cavity.grid, phi)
        assert float(divergence.abs().max()) < 1e-6

    @pytest.mark.parametrize(
        ("nu", "lid"), [(0.1, 1.0), (0.05, 2.0)], ids=["viscous", "fast"]
    )
    def test_converged_upper_flow_follows_the_lid(
        self, cavity: Cavity, nu: float, lid: float
    ) -> None:
        mean = _solve_mean(cavity, nu, lid)
        assert 0.0 < mean < lid

    def test_fixed_point_gradient_matches_finite_differences(
        self, cavity: Cavity
    ) -> None:
        nu, lid = _parameters(0.1, 1.0, grad=True)
        params = (nu, lid)
        result = FixedPointAdjoint(forward=TIGHT, backward=TIGHT).solve(
            cavity.problem(), params
        )
        mean = _upper_mean(cavity, result.state, params)
        mean.backward()
        assert result.diagnostics.backward is not None
        assert result.diagnostics.backward.converged
        eps = 1e-5
        d_lid = (
            _solve_mean(cavity, 0.1, 1.0 + eps)
            - _solve_mean(cavity, 0.1, 1.0 - eps)
        ) / (2 * eps)
        d_nu = (
            _solve_mean(cavity, 0.1 + eps, 1.0)
            - _solve_mean(cavity, 0.1 - eps, 1.0)
        ) / (2 * eps)
        lid_grad = lid.grad
        nu_grad = nu.grad
        assert lid_grad is not None
        assert nu_grad is not None
        assert float(lid_grad) == pytest.approx(d_lid, rel=1e-4)
        assert float(nu_grad) == pytest.approx(d_nu, rel=1e-3, abs=1e-8)

    def test_no_graph_without_differentiable_parameters(
        self, cavity: Cavity
    ) -> None:
        result = FixedPointAdjoint(forward=TIGHT, backward=TIGHT).solve(
            cavity.problem(), _parameters()
        )
        assert not any(value.requires_grad for value in result.state)
