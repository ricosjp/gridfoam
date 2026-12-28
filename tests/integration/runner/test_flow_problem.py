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
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from tests.helpers.cases import build_flow_case, channel_force_coeff, load_asset
from tests.helpers.grids import write_plate
from torch import Tensor

from gridfoam.adjoint import AdjointConvergenceError, IterationControl
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.config.post_process import PostProcessingConfig
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.field_names import PRESSURE, VELOCITY
from gridfoam.post.regions import BoxRegion, region_mean
from gridfoam.runner.flow_problem import (
    FlowConvergenceError,
    FlowParameters,
    FlowProblem,
    FlowResult,
    prepare_flow_problem,
)
from gridfoam.runner.runner import Runner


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


def _central(
    objective: Callable[[Tensor], Tensor], value: float, step: float
) -> float:
    with torch.no_grad():
        plus, minus = (
            float(objective(torch.tensor(v, dtype=torch.float64)))
            for v in (value + step, value - step)
        )
    return (plus - minus) / (2.0 * step)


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
    central = _central(objective, 0.2, _FD_STEP)
    assert abs(central) > 1e-6, "objective does not depend on eps"
    return abs(float(eps.grad) - central) / abs(central)


class TestNumerics:
    """Supported laminar problems return a finite final state."""

    @pytest.mark.parametrize("algorithm", ["SIMPLE", "PISO", "PIMPLE"])
    @pytest.mark.parametrize("steps", [1, 3])
    def test_fixed_steps_match_normal_execution(
        self, tmp_path: Path, algorithm: str, steps: int
    ) -> None:
        config = _tight(build_flow_case(tmp_path, algorithm=algorithm))
        case = Runner.from_config(config).prepare()
        flow = prepare_flow_problem(config)
        start = _perturbed_velocity(flow)
        velocity = case.fields[VELOCITY].with_data(start.clone())
        case.state = case.state.with_fields(
            {VELOCITY: velocity}
        ).with_initial_flow(PRESSURE)
        dt = config.simulator.control.delta_t
        expected = case.step(1, dt, dt, dt)
        for index in range(2, steps + 1):
            expected = case.step(index, index * dt, dt, dt)

        result = flow.solve(start, steps=steps)
        for got, wanted in (
            (result.velocity, expected.velocity),
            (result.pressure, expected.pressure),
        ):
            torch.testing.assert_close(got.data, wanted.data)
        torch.testing.assert_close(result.phi.single, expected.phi.single)
        torch.testing.assert_close(result.phi.domain, expected.phi.domain)
        assert [r.name for r in result.records] == [
            r.name for r in expected.records
        ]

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

    def test_equation_only_case_is_rejected(self) -> None:
        case = Path(__file__).parents[3] / "examples/extending/custom_equation"
        with pytest.raises(NotImplementedError, match="incompressible flow"):
            prepare_flow_problem(case / "case.yaml")

    def test_non_newtonian_transport_is_rejected(self) -> None:
        config = load_asset(
            "laminar/simple.yaml",
            transport={
                "type": "BirdCarreau",
                "nu0": 0.1,
                "nuInf": 0.01,
                "k": 1.0,
                "n": 0.5,
            },
        )
        with pytest.raises(NotImplementedError, match="Newtonian transport"):
            prepare_flow_problem(config)

    def test_extra_field_is_rejected(self, tmp_path: Path) -> None:
        case = build_flow_case(tmp_path).model_dump(by_alias=True)
        fields = case["simulator"]["conditions"]
        fields["extra"] = fields["p"]
        with pytest.raises(NotImplementedError, match="only U and p"):
            prepare_flow_problem(GridfoamConfig.model_validate(case))

    def test_potential_flow_is_rejected_before_solver_lookup(
        self, tmp_path: Path
    ) -> None:
        case = build_flow_case(tmp_path).model_dump(by_alias=True)
        case["simulator"]["fvSolution"]["potentialFlow"] = {}
        with pytest.raises(NotImplementedError, match="potential-flow"):
            prepare_flow_problem(GridfoamConfig.model_validate(case))

    @pytest.mark.parametrize(
        ("asset", "message"),
        [
            ("heat/simple_boussinesq.yaml", "heat/radiation"),
            ("ras/simple_k_epsilon.yaml", "laminar Stokes"),
        ],
    )
    def test_unsupported_physics_is_rejected_before_field_checks(
        self, asset: str, message: str
    ) -> None:
        with pytest.raises(NotImplementedError, match=message):
            prepare_flow_problem(load_asset(asset))

    def test_transient_problem_rejects_adaptive_steps(
        self, tmp_path: Path
    ) -> None:
        case = build_flow_case(tmp_path, algorithm="PISO")
        sim = case.simulator
        control = sim.control.model_copy(
            update={"adjust_time_step": True, "max_co": 0.5}
        )
        sim = sim.model_copy(update={"control": control})
        with pytest.raises(NotImplementedError, match="fixed deltaT"):
            prepare_flow_problem(case.model_copy(update={"simulator": sim}))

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
                {"mode": "unknown", "steps": 1},
                "mode",
                id="unknown-mode",
                marks=pytest.mark.untyped_input,
            ),
            pytest.param(
                {"mode": "fixed_point", "steps": 1},
                "steps",
                id="fixed-point-with-steps",
            ),
            pytest.param(
                {"steps": 1, "backward": IterationControl()},
                "backward",
                id="unrolled-with-backward",
            ),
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

    @pytest.mark.parametrize(
        ("components", "value", "device", "message"),
        [
            (2, 0.0, "cpu", "shape"),
            (3, math.nan, "cpu", "finite floating"),
            (3, 0.0, "meta", "grid device"),
        ],
        ids=["wrong-shape", "nonfinite", "wrong-device"],
    )
    def test_invalid_initial_velocity_is_rejected(
        self,
        problem: FlowProblem,
        components: int,
        value: float,
        device: str,
        message: str,
    ) -> None:
        wrong = torch.full(
            (problem.grid.num_cells, components), value, device=device
        )
        with pytest.raises(ValueError, match=message):
            problem.solve(wrong, steps=1)

    def test_unmet_tolerance_raises_convergence_error(
        self, problem: FlowProblem
    ) -> None:
        """One iteration from a perturbed field cannot reach a tight limit."""
        control = IterationControl(max_iterations=1, atol=1e-14, rtol=0.0)
        with pytest.raises(FlowConvergenceError, match="did not converge"):
            problem.solve(_perturbed_velocity(problem), convergence=control)

    def test_fixed_point_uses_separate_forward_and_backward_limits(
        self, problem: FlowProblem
    ) -> None:
        limit = IterationControl(max_iterations=1, atol=1e-14, rtol=0.0)
        with pytest.raises(
            AdjointConvergenceError, match="forward fixed point"
        ):
            problem.solve(
                _perturbed_velocity(problem),
                mode="fixed_point",
                convergence=limit,
            )

        nu = torch.tensor(0.01, dtype=torch.float64, requires_grad=True)
        result = problem.solve(
            mode="fixed_point", parameters=FlowParameters(nu=nu), backward=limit
        )
        with pytest.raises(
            AdjointConvergenceError, match="adjoint fixed point"
        ):
            result.pressure.data.mean().backward()

    def test_unconverged_differentiated_solve_notes_field_and_step(
        self, tmp_path: Path
    ) -> None:
        config = build_flow_case(tmp_path)
        simulator = config.simulator
        solution = simulator.fv_solution
        starved = {
            name: solver.model_copy(
                update={"tolerance": 1e-14, "rel_tol": 0.0, "max_iter": 1}
            )
            for name, solver in solution.solvers.items()
        }
        starved |= {f"{name}Final": solver for name, solver in starved.items()}
        config = config.model_copy(
            update={
                "simulator": simulator.model_copy(
                    update={
                        "fv_solution": solution.model_copy(
                            update={"solvers": starved}
                        )
                    }
                )
            }
        )
        problem = prepare_flow_problem(config)
        velocity = _perturbed_velocity(problem).requires_grad_(True)
        with pytest.raises(RuntimeError, match="did not converge") as info:
            problem.solve(velocity, steps=1)
        notes = "\n".join(getattr(info.value, "__notes__", ()))
        assert "while solving" in notes
        assert "at step 1" in notes


def _wall_problem(tmp_path: Path) -> FlowProblem:
    """No-slip channel whose steady state depends on nu and inflow."""
    config = build_flow_case(tmp_path, resolution=(8, 8, 1), walls="noSlip")
    return prepare_flow_problem(_tight(config))


def _parameters(nu: Tensor, speed: Tensor) -> FlowParameters:
    """Viscosity and a uniform inflow ``speed * (1, 0, 0)``."""
    direction = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    return FlowParameters(
        nu=nu, dirichlet={VELOCITY: {Patch.X_MINUS: speed * direction}}
    )


def _mean_pressure(result: FlowResult) -> Tensor:
    return result.pressure.data.mean()


_FORWARD = IterationControl(max_iterations=3000, atol=1e-12, rtol=0.0)
_BACKWARD = IterationControl(max_iterations=3000, atol=1e-12, rtol=0.0)


class TestParameters:
    """Viscosity and boundary values bound into unrolled and adjoint solves."""

    def test_case_values_as_parameters_change_nothing(
        self, problem: FlowProblem
    ) -> None:
        start = _perturbed_velocity(problem)
        reference = problem.solve(start, steps=3)
        bound = problem.solve(
            start,
            parameters=_parameters(
                torch.tensor(0.01, dtype=torch.float64),
                torch.tensor(1.0, dtype=torch.float64),
            ),
            steps=3,
        )
        torch.testing.assert_close(bound.velocity.data, reference.velocity.data)
        torch.testing.assert_close(bound.pressure.data, reference.pressure.data)

    def test_layout_round_trip_keeps_names(self) -> None:
        parameters = _parameters(
            torch.tensor(0.1, dtype=torch.float64),
            torch.tensor(2.0, dtype=torch.float64),
        )
        layout = parameters.layout()
        restored = layout.unpack(layout.pack(parameters))
        assert restored.layout() == layout
        assert restored.nu is parameters.nu
        assert (
            restored.dirichlet[VELOCITY][Patch.X_MINUS]
            is parameters.dirichlet[VELOCITY][Patch.X_MINUS]
        )

    def test_layout_rejects_missing_parameters(self) -> None:
        layout = FlowParameters(nu=torch.tensor(0.1)).layout()
        with pytest.raises(ValueError, match="parameters do not match"):
            layout.pack(FlowParameters())
        with pytest.raises(ValueError, match="parameter count"):
            layout.unpack(())

    @pytest.mark.parametrize("name", ["nu", "speed"])
    def test_unrolled_parameter_gradient_matches_finite_differences(
        self, tmp_path: Path, name: str
    ) -> None:
        problem = _wall_problem(tmp_path)

        def objective(value: Tensor) -> Tensor:
            nu = value if name == "nu" else torch.tensor(0.1, dtype=value.dtype)
            speed = (
                value if name == "speed" else torch.ones((), dtype=value.dtype)
            )
            result = problem.solve(parameters=_parameters(nu, speed), steps=10)
            return _mean_pressure(result)

        point = 0.1 if name == "nu" else 1.0
        value = torch.tensor(point, dtype=torch.float64, requires_grad=True)
        objective(value).backward()
        assert value.grad is not None
        central = _central(objective, point, 1e-5 * point)
        assert abs(central) > 1e-6
        assert abs(float(value.grad) - central) < _FD_TOLERANCE * abs(central)

    def test_fixed_point_forward_matches_converged_unroll(
        self, tmp_path: Path
    ) -> None:
        problem = _wall_problem(tmp_path)
        parameters = _parameters(
            torch.tensor(0.1, dtype=torch.float64),
            torch.tensor(1.0, dtype=torch.float64),
        )
        with torch.no_grad():
            unrolled = problem.solve(
                mode="unrolled", parameters=parameters, convergence=_FORWARD
            )
            fixed = problem.solve(
                mode="fixed_point", parameters=parameters, convergence=_FORWARD
            )
        assert unrolled.adjoint is None
        assert fixed.convergence is not None and fixed.convergence.converged
        assert fixed.adjoint is not None
        assert fixed.iterations == unrolled.iterations
        torch.testing.assert_close(fixed.velocity.data, unrolled.velocity.data)
        torch.testing.assert_close(fixed.pressure.data, unrolled.pressure.data)

    def test_fixed_point_gradient_matches_finite_differences(
        self, tmp_path: Path
    ) -> None:
        problem = _wall_problem(tmp_path)

        def objective(nu: Tensor, speed: Tensor) -> Tensor:
            result = problem.solve(
                mode="fixed_point",
                parameters=_parameters(nu, speed),
                convergence=_FORWARD,
                backward=_BACKWARD,
            )
            return _mean_pressure(result)

        nu = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
        speed = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        objective(nu, speed).backward()
        assert nu.grad is not None and speed.grad is not None
        one = torch.ones((), dtype=torch.float64)
        for grad, central in (
            (nu.grad, _central(lambda v: objective(v, one), 0.1, 1e-6)),
            (
                speed.grad,
                _central(lambda v: objective(0.1 * one, v), 1.0, 1e-5),
            ),
        ):
            assert abs(central) > 1e-6
            assert abs(float(grad) - central) < 1e-5 * abs(central)

    def test_fixed_point_excludes_both_initial_guesses_from_gradients(
        self, tmp_path: Path
    ) -> None:
        problem = _wall_problem(tmp_path)
        velocity = torch.zeros(problem.grid.num_cells, 3, dtype=torch.float64)
        velocity[:, 0] = 1.0
        velocity.requires_grad_()
        pressure = torch.ones(
            problem.grid.num_cells, dtype=torch.float64, requires_grad=True
        )
        nu = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
        result = problem.solve(
            mode="fixed_point",
            parameters=_parameters(nu, torch.ones((), dtype=torch.float64)),
            initial_velocity=velocity,
            initial_pressure=pressure,
            convergence=_FORWARD,
            backward=_BACKWARD,
        )
        _mean_pressure(result).backward()
        assert velocity.grad is None
        assert pressure.grad is None
        assert nu.grad is not None

    @pytest.mark.parametrize(
        ("nu", "message"),
        [
            (torch.tensor(-1.0), "finite and positive"),
            (torch.tensor(0.0), "finite and positive"),
            (torch.tensor(math.inf), "finite and positive"),
            (torch.tensor(0.1, device="meta"), "grid device"),
            (torch.ones(1), "floating scalar tensor"),
            (torch.tensor(1), "floating scalar tensor"),
        ],
        ids=["negative", "zero", "infinite", "wrong-device", "vector", "int"],
    )
    def test_invalid_viscosity_is_rejected(
        self, problem: FlowProblem, nu: Tensor, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            problem.solve(parameters=FlowParameters(nu=nu), steps=1)

    def test_dirichlet_on_outlet_is_rejected(
        self, problem: FlowProblem
    ) -> None:
        parameters = FlowParameters(
            dirichlet={VELOCITY: {Patch.X_PLUS: torch.zeros(3)}}
        )
        with pytest.raises(ValueError, match="fixedValue"):
            problem.solve(parameters=parameters, steps=1)

    def test_fixed_point_on_transient_case_is_rejected(
        self, tmp_path: Path
    ) -> None:
        config = build_flow_case(
            tmp_path, algorithm="PISO", end_time=0.1, delta_t=0.1
        )
        problem = prepare_flow_problem(config)
        with pytest.raises(ValueError, match="require SIMPLE"):
            problem.solve(mode="fixed_point")

    def test_fixed_point_compatibility_preserves_forward_limit(
        self, problem: FlowProblem
    ) -> None:
        with pytest.raises(
            AdjointConvergenceError, match="forward fixed point"
        ):
            problem.solve_fixed_point(
                FlowParameters(),
                initial_velocity=_perturbed_velocity(problem),
                forward=IterationControl(max_iterations=1),
            )

    def test_parameters_equality_handles_vector_dirichlet(self) -> None:
        direction = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
        first = FlowParameters(dirichlet={VELOCITY: {Patch.X_MINUS: direction}})
        second = FlowParameters(
            dirichlet={VELOCITY: {Patch.X_MINUS: direction.clone()}}
        )
        assert first == first
        assert first != second

    def test_empty_dirichlet_field_entry_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="has no patches"):
            FlowParameters(dirichlet={VELOCITY: {}})

    def test_fixed_point_force_gradient_includes_direct_nu_dependence(
        self, tmp_path: Path
    ) -> None:
        config = _tight(
            build_flow_case(tmp_path, resolution=(8, 8, 1), walls="noSlip")
        )
        post = PostProcessingConfig.model_validate(
            {"forceCoeff": channel_force_coeff()}
        )
        simulator = config.simulator.model_copy(
            update={"post_processing": post}
        )
        problem = prepare_flow_problem(
            config.model_copy(update={"simulator": simulator})
        )
        one = torch.ones((), dtype=torch.float64)

        def drag(nu: Tensor) -> Tensor:
            result = problem.solve(
                mode="fixed_point",
                parameters=_parameters(nu, one),
                convergence=_FORWARD,
                backward=_BACKWARD,
                evaluate_forces=True,
            )
            assert result.forces is not None
            return result.forces.coefficients.Cd

        nu = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
        drag(nu).backward()
        assert nu.grad is not None
        central = _central(drag, 0.1, 1e-6)
        assert abs(central) > 1e-6
        assert abs(float(nu.grad) - central) < 1e-5 * abs(central)


def _inflow_cells(problem: FlowProblem, speed: float) -> Tensor:
    """Cell velocity ``speed * (1, 0, 0)`` padded with NaN elsewhere."""
    values = torch.full(
        (problem.grid.num_cells, 3), math.nan, dtype=torch.float64
    )
    (side,) = problem.grid.patches[Patch.X_MINUS]
    values[side.adj_cells] = torch.tensor(
        [speed, 0.0, 0.0], dtype=torch.float64
    )
    return values


class TestInitialPressure:
    """Starting pressure as a differentiable input."""

    def test_case_pressure_as_input_changes_nothing(
        self, problem: FlowProblem
    ) -> None:
        start = _perturbed_velocity(problem)
        reference = problem.solve(start, steps=3)
        case = torch.zeros(problem.grid.num_cells, dtype=torch.float64)
        bound = problem.solve(start, initial_pressure=case, steps=3)
        torch.testing.assert_close(bound.velocity.data, reference.velocity.data)
        torch.testing.assert_close(bound.pressure.data, reference.pressure.data)

    def test_gradient_matches_finite_differences(
        self, problem: FlowProblem
    ) -> None:
        start = _perturbed_velocity(problem)
        x = problem.grid.cell_centers
        shape = torch.sin(3.0 * x[:, 0]) * torch.cos(2.0 * x[:, 1])

        def objective(eps: Tensor) -> Tensor:
            result = problem.solve(start, initial_pressure=eps * shape, steps=3)
            return (result.velocity.data[:, 0] ** 2).sum()

        eps = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        objective(eps).backward()
        assert eps.grad is not None
        central = _central(objective, 0.0, _FD_STEP)
        assert abs(central) > 1e-6
        assert abs(float(eps.grad) - central) < _FD_TOLERANCE * abs(central)

    def test_wrong_shape_is_rejected(self, problem: FlowProblem) -> None:
        pressure = torch.zeros(problem.grid.num_cells, 1, dtype=torch.float64)
        with pytest.raises(ValueError, match="initial_pressure must have"):
            problem.solve(initial_pressure=pressure, steps=1)


class TestDirichletFromCells:
    """Cell-format boundary values gathered at patch-adjacent cells."""

    def test_fixed_value_patches_lists_bindable_patches(
        self, tmp_path: Path
    ) -> None:
        config = build_flow_case(tmp_path, resolution=(4, 1, 1))
        problem = prepare_flow_problem(config)
        assert problem.fixed_value_patches("U") == (Patch.X_MINUS,)
        assert problem.fixed_value_patches("p") == (Patch.X_PLUS,)

    def test_periodic_axis_has_no_faces_to_bind(self, tmp_path: Path) -> None:
        case = build_flow_case(tmp_path).model_dump(by_alias=True)
        case["fluxel"]["periodic"] = (True, False, False)
        problem = prepare_flow_problem(GridfoamConfig.model_validate(case))
        assert problem.fixed_value_patches("U") == ()
        assert problem.fixed_value_patches("p") == ()

    def test_uniform_cells_match_uniform_patch_value(
        self, tmp_path: Path
    ) -> None:
        problem = _wall_problem(tmp_path)
        nu = torch.tensor(0.1, dtype=torch.float64)
        values = _inflow_cells(problem, 1.5)
        faces = problem.dirichlet_from_cells("U", values, [Patch.X_MINUS])
        assert faces[Patch.X_MINUS].shape == (
            problem.grid.patches[Patch.X_MINUS][0].num_faces,
            3,
        )
        gathered = problem.solve(
            parameters=FlowParameters(nu=nu, dirichlet={VELOCITY: faces}),
            steps=5,
        )
        uniform = problem.solve(
            parameters=_parameters(nu, torch.tensor(1.5, dtype=torch.float64)),
            steps=5,
        )
        torch.testing.assert_close(
            gathered.velocity.data, uniform.velocity.data
        )

    def test_gradient_reaches_only_adjacent_cells(self, tmp_path: Path) -> None:
        problem = _wall_problem(tmp_path)
        values = torch.nan_to_num(_inflow_cells(problem, 1.0)).requires_grad_()
        faces = problem.dirichlet_from_cells("U", values, [Patch.X_MINUS])
        result = problem.solve(
            parameters=FlowParameters(dirichlet={VELOCITY: faces}), steps=3
        )
        _mean_pressure(result).backward()
        assert values.grad is not None
        (side,) = problem.grid.patches[Patch.X_MINUS]
        adjacent = torch.zeros(problem.grid.num_cells, dtype=torch.bool)
        adjacent[side.adj_cells] = True
        assert values.grad[~adjacent].abs().max() == 0.0
        assert values.grad[adjacent].abs().max() > 0.0

    @pytest.mark.parametrize(
        ("patches", "message"),
        [
            pytest.param([Patch.X_PLUS], "not a fixedValue", id="outlet"),
            pytest.param(None, "must be finite", id="nan-at-inlet"),
        ],
    )
    def test_invalid_requests_are_rejected(
        self,
        tmp_path: Path,
        patches: list[Patch] | None,
        message: str,
    ) -> None:
        problem = _wall_problem(tmp_path)
        values = _inflow_cells(problem, 1.0)
        (side,) = problem.grid.patches[Patch.X_MINUS]
        values[side.adj_cells[0]] = math.nan
        with pytest.raises(ValueError, match=message):
            problem.dirichlet_from_cells("U", values, patches)

    def test_unknown_field_is_rejected(self, problem: FlowProblem) -> None:
        values = torch.zeros(problem.grid.num_cells, dtype=torch.float64)
        with pytest.raises(ValueError, match="unknown case field"):
            problem.dirichlet_from_cells("T", values)

    def test_two_sided_patch_is_ambiguous(self, tmp_path: Path) -> None:
        case = build_flow_case(
            tmp_path, mesh_path=write_plate(tmp_path), resolution=(8, 8, 1)
        ).model_dump(by_alias=True)
        for field in ("U", "p"):
            boundary = case["simulator"]["conditions"][field]["boundary"]
            boundary["inlet"]["patches"].append("_default")
        problem = prepare_flow_problem(GridfoamConfig.model_validate(case))
        values = torch.zeros(problem.grid.num_cells, 3)
        with pytest.raises(ValueError, match="faces on 2 boundary sides"):
            problem.dirichlet_from_cells("U", values, ["_default"])

    def test_integer_cells_are_rejected(self, problem: FlowProblem) -> None:
        values = torch.ones(problem.grid.num_cells, 3, dtype=torch.int64)
        with pytest.raises(ValueError, match="cell values must be floating"):
            problem.dirichlet_from_cells("U", values)
