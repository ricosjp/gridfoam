"""FlowProblem: supported solves and the restrictions of its fixed setup."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch

from gridfoam.adjoint import IterationControl
from gridfoam.meta.config import GridfoamConfig
from gridfoam.runner.flow_problem import (
    FlowConvergenceError,
    FlowProblem,
    prepare_flow_problem,
)

type CaseFactory = Callable[..., GridfoamConfig]


@pytest.fixture
def problem(flow_case: CaseFactory) -> FlowProblem:
    """Laminar SIMPLE channel prepared once."""
    return prepare_flow_problem(flow_case())


def _perturbed_velocity(problem: FlowProblem) -> torch.Tensor:
    """Smooth velocity that is not the steady state of the channel."""
    x = problem.grid.cell_centers
    bump = 0.3 * torch.sin(3.0 * x[:, 0]) * torch.cos(2.0 * x[:, 1])
    velocity = torch.zeros(problem.grid.num_cells, 3, dtype=x.dtype)
    velocity[:, 0] = 1.0 + bump
    velocity[:, 1] = 0.5 * bump
    return velocity


class TestNumerics:
    """Supported laminar problems return a finite final state."""

    def test_simple_solve_is_finite_and_steady(
        self, problem: FlowProblem
    ) -> None:
        """Uniform inflow is already steady, so one update leaves it alone."""
        result = problem.solve(steps=1)
        assert result.iterations == 1
        assert result.time == 0.0
        assert result.convergence is None
        assert torch.isfinite(result.velocity.data).all()
        assert torch.isfinite(result.pressure.data).all()
        assert torch.isfinite(result.phi.single).all()
        expected = torch.zeros_like(result.velocity.data)
        expected[:, 0] = 1.0
        torch.testing.assert_close(
            result.velocity.data, expected, rtol=0.0, atol=1e-8
        )

    def test_transient_solve_advances_time(
        self, flow_case: CaseFactory
    ) -> None:
        """PISO steps from time zero with the configured fixed ``deltaT``."""
        config = flow_case(algorithm="PISO", end_time=0.2, delta_t=0.1)
        result = prepare_flow_problem(config).solve(steps=2)
        assert result.iterations == 2
        assert result.time == pytest.approx(0.2)
        assert torch.isfinite(result.velocity.data).all()

    def test_initial_velocity_enters_the_solve(
        self, problem: FlowProblem
    ) -> None:
        """A perturbed start relaxes toward the uniform steady flow."""
        start = _perturbed_velocity(problem)
        result = problem.solve(start, steps=3)
        assert torch.isfinite(result.velocity.data).all()
        error_before = (start[:, 0] - 1.0).abs().max()
        error_after = (result.velocity.data[:, 0] - 1.0).abs().max()
        assert error_after < error_before

    def test_convergence_control_stops_a_steady_field(
        self, problem: FlowProblem
    ) -> None:
        """An already steady field meets the update tolerance at once."""
        result = problem.solve(convergence=IterationControl(max_iterations=5))
        assert result.iterations == 1
        assert result.convergence is not None
        assert result.convergence.converged


class TestErrorHandling:
    """Cases and calls outside the supported laminar, fixed-grid problem."""

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            pytest.param(
                {"motion": "dynamic"}, "static grid", id="dynamic-grid"
            ),
            pytest.param(
                {
                    "algorithm": "PISO",
                    "end_time": 0.1,
                    "delta_t": 0.1,
                    "ddt": "CrankNicolson 0.9",
                },
                "require Euler ddt",
                id="crank-nicolson",
            ),
            pytest.param(
                {
                    "algorithm": "PIMPLE",
                    "end_time": 0.1,
                    "delta_t": 0.1,
                    "residual": {"p": 1e-3},
                },
                "fixed PIMPLE correctors",
                id="pimple-residual-control",
            ),
        ],
    )
    def test_unsupported_case(
        self,
        flow_case: CaseFactory,
        options: dict[str, object],
        message: str,
    ) -> None:
        with pytest.raises(NotImplementedError, match=message):
            prepare_flow_problem(flow_case(**options))

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            pytest.param({}, "exactly one of steps", id="no-stop-rule"),
            pytest.param(
                {"steps": 1, "convergence": IterationControl()},
                "exactly one of steps",
                id="two-stop-rules",
            ),
            pytest.param({"steps": 0}, "positive integer", id="zero-steps"),
            pytest.param(
                {"steps": 1, "evaluate_forces": True},
                "requires forceCoeff",
                id="forces-without-config",
            ),
        ],
    )
    def test_invalid_solve_arguments(
        self,
        problem: FlowProblem,
        kwargs: dict[str, Any],
        message: str,
    ) -> None:
        with pytest.raises(ValueError, match=message):
            problem.solve(**kwargs)

    def test_convergence_requires_simple(self, flow_case: CaseFactory) -> None:
        config = flow_case(algorithm="PISO", end_time=0.1, delta_t=0.1)
        problem = prepare_flow_problem(config)
        with pytest.raises(ValueError, match=r"requires a steady algorithm"):
            problem.solve(convergence=IterationControl())

    def test_initial_velocity_shape(self, problem: FlowProblem) -> None:
        wrong = torch.zeros(problem.grid.num_cells, 2, dtype=torch.float64)
        with pytest.raises(ValueError, match="shape"):
            problem.solve(wrong, steps=1)

    def test_unmet_tolerance_raises(self, problem: FlowProblem) -> None:
        """One iteration from a perturbed field cannot reach a tight limit."""
        control = IterationControl(max_iterations=1, atol=1e-14, rtol=0.0)
        with pytest.raises(FlowConvergenceError, match="did not converge"):
            problem.solve(_perturbed_velocity(problem), convergence=control)
