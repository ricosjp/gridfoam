"""FlowProblem: supported solves, gradients and the fixed-setup limits.

The gradient tests start from uniform flow plus ``eps`` times a
smooth bump and differentiate the mean upper-half ``u`` after the
executed updates.  Autograd treats each linear solve as exact, so
the solves are converged to 1e-13; with ``relTol 0.1`` the mismatch
grows to order one.  ``verifications/gradients/gradients`` runs the
full study.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch
from tests.helpers.cases import build_flow_case
from torch import Tensor

from gridfoam.adjoint import IterationControl
from gridfoam.meta.config import GridfoamConfig
from gridfoam.post.regions import BoxRegion, region_mean
from gridfoam.runner.flow_problem import (
    FlowConvergenceError,
    FlowProblem,
    prepare_flow_problem,
)


@pytest.fixture
def problem(tmp_path: Path) -> FlowProblem:
    """Laminar SIMPLE channel prepared once."""
    return prepare_flow_problem(build_flow_case(tmp_path))


def _perturbed_velocity(problem: FlowProblem) -> torch.Tensor:
    """Smooth velocity that is not the steady state of the channel."""
    x = problem.grid.cell_centers
    bump = 0.3 * torch.sin(3.0 * x[:, 0]) * torch.cos(2.0 * x[:, 1])
    velocity = torch.zeros(problem.grid.num_cells, 3, dtype=x.dtype)
    velocity[:, 0] = 1.0 + bump
    velocity[:, 1] = 0.5 * bump
    return velocity


_FD_STEP = 1e-4
# Central differences with h = 1e-4 are accurate to about 1e-8 relative
# here; the bound leaves room for the 1e-13 solver tolerance.
_FD_TOLERANCE = 1e-6


def _tight(config: GridfoamConfig) -> GridfoamConfig:
    """Copy of ``config`` with every linear solve converged to 1e-13."""
    simulator = config.simulator
    solution = simulator.fv_solution
    tight = {
        name: solver.model_copy(
            update={"tolerance": 1e-13, "rel_tol": 0.0, "max_iter": 5000}
        )
        for name, solver in solution.solvers.items()
    }
    tight |= {f"{name}Final": solver for name, solver in tight.items()}
    solution = solution.model_copy(update={"solvers": tight})
    simulator = simulator.model_copy(update={"fv_solution": solution})
    return config.model_copy(update={"simulator": simulator})


def _gradient_mismatch(config: GridfoamConfig, steps: int) -> float:
    """Relative difference of autograd and the central difference."""
    problem = prepare_flow_problem(_tight(config))
    grid = problem.grid
    x_coord, y_coord = grid.cell_centers[:, 0], grid.cell_centers[:, 1]
    bump = torch.zeros(grid.num_cells, 3, dtype=grid.dtype)
    bump[:, 0] = torch.sin(math.pi * x_coord) * torch.sin(math.pi * y_coord)
    bump[:, 1] = 0.5 * torch.sin(2.0 * math.pi * x_coord)
    start = torch.zeros(grid.num_cells, 3, dtype=grid.dtype)
    start[:, 0] = 1.0
    upper = BoxRegion((0.0, 0.5, 0.0), (1.0, 1.0, 0.1)).select(grid)

    def objective(eps: Tensor) -> Tensor:
        result = problem.solve(start + eps * bump, steps=steps)
        return region_mean(result.velocity, upper, component=0)

    eps = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    objective(eps).backward()
    assert eps.grad is not None
    with torch.no_grad():
        plus, minus = (
            float(objective(torch.tensor(value, dtype=torch.float64)))
            for value in (0.2 + _FD_STEP, 0.2 - _FD_STEP)
        )
    central = (plus - minus) / (2.0 * _FD_STEP)
    assert abs(central) > 1e-6, "objective does not depend on eps"
    return abs(float(eps.grad) - central) / abs(central)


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

    def test_transient_solve_advances_time_by_delta_t(
        self, tmp_path: Path
    ) -> None:
        """PISO steps from time zero with the configured fixed ``deltaT``."""
        config = build_flow_case(
            tmp_path, algorithm="PISO", end_time=0.2, delta_t=0.1
        )
        result = prepare_flow_problem(config).solve(steps=2)
        assert result.iterations == 2
        assert result.time == pytest.approx(0.2)
        assert torch.isfinite(result.velocity.data).all()

    def test_perturbed_initial_velocity_relaxes_toward_steady_flow(
        self, problem: FlowProblem
    ) -> None:
        """A perturbed start relaxes toward the uniform steady flow."""
        start = _perturbed_velocity(problem)
        result = problem.solve(start, steps=3)
        assert torch.isfinite(result.velocity.data).all()
        error_before = (start[:, 0] - 1.0).abs().max()
        error_after = (result.velocity.data[:, 0] - 1.0).abs().max()
        assert error_after < error_before

    def test_convergence_control_stops_steady_field_after_one_iteration(
        self, problem: FlowProblem
    ) -> None:
        """An already steady field meets the update tolerance at once."""
        result = problem.solve(convergence=IterationControl(max_iterations=5))
        assert result.iterations == 1
        assert result.convergence is not None
        assert result.convergence.converged

    def test_simple_gradient_matches_finite_differences(
        self, tmp_path: Path
    ) -> None:
        config = build_flow_case(tmp_path, resolution=(8, 8, 1), end_time=10)
        assert _gradient_mismatch(config, steps=10) < _FD_TOLERANCE

    def test_piso_gradient_matches_finite_differences(
        self, tmp_path: Path
    ) -> None:
        config = build_flow_case(
            tmp_path,
            algorithm="PISO",
            resolution=(8, 8, 1),
            end_time=0.25,
            delta_t=0.05,
            n_correctors=2,
        )
        assert _gradient_mismatch(config, steps=5) < _FD_TOLERANCE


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
    def test_unsupported_case_is_rejected_at_preparation(
        self,
        tmp_path: Path,
        options: dict[str, Any],
        message: str,
    ) -> None:
        with pytest.raises(NotImplementedError, match=message):
            prepare_flow_problem(build_flow_case(tmp_path, **options))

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
    def test_invalid_solve_arguments_are_rejected(
        self,
        problem: FlowProblem,
        kwargs: dict[str, Any],
        message: str,
    ) -> None:
        with pytest.raises(ValueError, match=message):
            problem.solve(**kwargs)

    def test_convergence_control_on_transient_case_is_rejected(
        self, tmp_path: Path
    ) -> None:
        config = build_flow_case(
            tmp_path, algorithm="PISO", end_time=0.1, delta_t=0.1
        )
        problem = prepare_flow_problem(config)
        with pytest.raises(ValueError, match=r"requires a steady algorithm"):
            problem.solve(convergence=IterationControl())

    def test_initial_velocity_with_wrong_shape_is_rejected(
        self, problem: FlowProblem
    ) -> None:
        wrong = torch.zeros(problem.grid.num_cells, 2, dtype=torch.float64)
        with pytest.raises(ValueError, match="shape"):
            problem.solve(wrong, steps=1)

    def test_unmet_tolerance_raises_convergence_error(
        self, problem: FlowProblem
    ) -> None:
        """One iteration from a perturbed field cannot reach a tight limit."""
        control = IterationControl(max_iterations=1, atol=1e-14, rtol=0.0)
        with pytest.raises(FlowConvergenceError, match="did not converge"):
            problem.solve(_perturbed_velocity(problem), convergence=control)
