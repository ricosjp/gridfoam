"""Implicit differentiation of converged stationary iterations."""

from __future__ import annotations

from collections.abc import Callable
from typing import override

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from torch import Tensor

from gridfoam.adjoint import (
    AdjointConvergenceError,
    FixedPointAdjoint,
    IAdjointProblem,
    IFixedPointProblem,
    IterationControl,
    TensorState,
)

DTYPE = torch.float64


def _as_float(value: Tensor | None) -> float:
    """Read one scalar from a tensor the checker treats as optional."""
    assert value is not None
    return float(value)


class _Map(IFixedPointProblem):
    """Problem defined by plain callables."""

    def __init__(
        self,
        step: Callable[[TensorState, TensorState], TensorState],
        initial: Callable[[TensorState], TensorState],
    ) -> None:
        self._step = step
        self._initial = initial
        self.calls = 0

    @override
    def initial_state(self, parameters: TensorState) -> TensorState:
        return self._initial(parameters)

    @override
    def step(self, state: TensorState, parameters: TensorState) -> TensorState:
        self.calls += 1
        return self._step(state, parameters)


def _scalar(value: float, *, grad: bool = True) -> Tensor:
    return torch.tensor(value, dtype=DTYPE, requires_grad=grad)


def _affine(contraction: float) -> _Map:
    """``x <- a x + theta`` with fixed point ``theta / (1 - a)``."""
    return _Map(
        lambda state, params: (contraction * state[0] + params[0],),
        lambda params: (torch.zeros_like(params[0]),),
    )


TIGHT = IterationControl(max_iterations=500, atol=1e-13, rtol=1e-12)


def _method() -> FixedPointAdjoint:
    return FixedPointAdjoint(forward=TIGHT, backward=TIGHT)


class _NotFixedPoint(IAdjointProblem):
    @override
    def initial_state(self, parameters: TensorState) -> TensorState:
        return parameters


class TestErrorHandling:
    """Invalid problems and non-converging iterations are reported."""

    def test_requires_a_fixed_point_problem(self) -> None:
        with pytest.raises(TypeError, match="fixed-point problem"):
            _method().solve(_NotFixedPoint(), (_scalar(1.0),))

    def test_parameters_must_be_floating_point(self) -> None:
        with pytest.raises(ValueError, match="floating-point"):
            _method().solve(_affine(0.5), (torch.tensor(1),))

    @pytest.mark.parametrize(
        "initial",
        [
            lambda params: (),
            lambda params: (torch.zeros(2, dtype=torch.int64),),
        ],
        ids=["empty", "integer"],
    )
    def test_state_must_be_floating_tensors(
        self, initial: Callable[[TensorState], TensorState]
    ) -> None:
        problem = _Map(lambda state, params: state, initial)
        with pytest.raises(ValueError, match="nonempty tuple of floating"):
            _method().solve(problem, (_scalar(1.0),))

    def test_divergent_forward_iteration(self) -> None:
        method = FixedPointAdjoint(forward=IterationControl(max_iterations=20))
        with pytest.raises(AdjointConvergenceError) as caught:
            method.solve(_affine(-1.0), (_scalar(1.0),))
        assert caught.value.stage == "forward fixed point"
        assert caught.value.report.iterations == 20
        assert not caught.value.report.converged

    def test_slow_forward_iteration_hits_the_limit(self) -> None:
        method = FixedPointAdjoint(
            forward=IterationControl(max_iterations=3, atol=1e-12, rtol=0)
        )
        with pytest.raises(AdjointConvergenceError, match="forward"):
            method.solve(_affine(0.9), (_scalar(1.0),))

    def test_changing_state_layout(self) -> None:
        problem = _Map(
            lambda state, params: (state[0], state[0]),
            lambda params: (torch.zeros(1, dtype=DTYPE),),
        )
        with pytest.raises(ValueError, match="layout changed"):
            _method().solve(problem, (_scalar(1.0),))

    def test_nonfinite_state(self) -> None:
        problem = _Map(
            lambda state, params: (state[0] * torch.nan,),
            lambda params: (torch.ones(1, dtype=DTYPE),),
        )
        with pytest.raises(FloatingPointError):
            _method().solve(problem, (_scalar(1.0),))

    def test_adjoint_iteration_hits_its_limit(self) -> None:
        method = FixedPointAdjoint(
            forward=TIGHT,
            backward=IterationControl(max_iterations=2, atol=1e-14, rtol=0),
        )
        result = method.solve(_affine(0.9), (_scalar(1.0),))
        with pytest.raises(AdjointConvergenceError) as caught:
            result.state[0].backward()
        assert caught.value.stage == "adjoint fixed point"

    def test_second_derivatives_are_not_supported(self) -> None:
        theta = _scalar(1.0)
        result = _method().solve(_affine(0.5), (theta,))
        with pytest.raises(NotImplementedError, match="first derivatives"):
            torch.autograd.grad(result.state[0], theta, create_graph=True)


class TestNumerics:
    """The converged state and its derivative match closed forms."""

    @pytest.mark.parametrize("contraction", [0.0, 0.5, -0.6, 0.8])
    def test_scalar_fixed_point_and_derivative(
        self, contraction: float
    ) -> None:
        theta = _scalar(2.0)
        result = _method().solve(_affine(contraction), (theta,))
        (state,) = result.state
        assert float(state) == pytest.approx(2.0 / (1.0 - contraction))
        state.backward()
        assert _as_float(theta.grad) == pytest.approx(1.0 / (1.0 - contraction))

    def test_vector_fixed_point_and_vjp(self) -> None:
        a = torch.tensor([[0.2, 0.1], [-0.3, 0.4]], dtype=DTYPE)
        b = torch.tensor([[1.0, 0.5], [0.0, 2.0]], dtype=DTYPE)
        weights = torch.tensor([0.7, -1.3], dtype=DTYPE)
        problem = _Map(
            lambda state, params: (a @ state[0] + b @ params[0],),
            lambda params: (torch.zeros(2, dtype=DTYPE),),
        )
        theta = torch.tensor([0.4, -0.9], dtype=DTYPE, requires_grad=True)
        (state,) = _method().solve(problem, (theta,)).state
        eye = torch.eye(2, dtype=DTYPE)
        expected_state = torch.linalg.solve(eye - a, b @ theta.detach())
        torch.testing.assert_close(state, expected_state)
        (weights @ state).backward()
        expected = b.T @ torch.linalg.solve((eye - a).T, weights)
        torch.testing.assert_close(theta.grad, expected)

    def test_nonlinear_derivative_matches_finite_differences(self) -> None:
        def step(state: TensorState, params: TensorState) -> TensorState:
            return (0.5 * torch.cos(state[0]) + params[0] ** 2,)

        problem = _Map(step, lambda params: (torch.zeros_like(params[0]),))

        def solve(value: float, *, grad: bool = False) -> Tensor:
            theta = _scalar(value, grad=grad)
            return _method().solve(problem, (theta,)).state[0]

        theta = _scalar(0.7)
        state = _method().solve(problem, (theta,)).state[0]
        state.backward()
        eps = 1e-6
        finite = (float(solve(0.7 + eps)) - float(solve(0.7 - eps))) / (
            2.0 * eps
        )
        assert _as_float(theta.grad) == pytest.approx(finite, rel=1e-6)

    def test_multiple_state_blocks_and_parameters(self) -> None:
        def step(state: TensorState, params: TensorState) -> TensorState:
            x, y = state
            alpha, beta = params
            return (0.3 * y + alpha, 0.2 * x + beta)

        problem = _Map(
            step,
            lambda params: (
                torch.zeros_like(params[0]),
                torch.zeros_like(params[1]),
            ),
        )
        alpha, beta = _scalar(1.0), _scalar(2.0)
        x, y = _method().solve(problem, (alpha, beta)).state
        det = 1.0 - 0.3 * 0.2
        assert _as_float(x) == pytest.approx((1.0 + 0.3 * 2.0) / det)
        assert _as_float(y) == pytest.approx((2.0 + 0.2 * 1.0) / det)
        (x + 2.0 * y).backward()
        assert _as_float(alpha.grad) == pytest.approx((1.0 + 2.0 * 0.2) / det)
        assert _as_float(beta.grad) == pytest.approx((0.3 + 2.0) / det)

    def test_unused_parameter_has_zero_gradient(self) -> None:
        problem = _Map(
            lambda state, params: (0.5 * state[0] + params[0],),
            lambda params: (torch.zeros_like(params[0]),),
        )
        used, unused = _scalar(1.0), _scalar(5.0)
        (state,) = _method().solve(problem, (used, unused)).state
        state.backward()
        assert _as_float(used.grad) == pytest.approx(2.0)
        assert _as_float(unused.grad) == 0.0

    def test_initial_state_does_not_change_the_fixed_point(self) -> None:
        problem = _Map(
            lambda state, params: (0.5 * state[0] + params[0],),
            lambda params: (torch.full_like(params[0], 100.0),),
        )
        (state,) = _method().solve(problem, (_scalar(1.0, grad=False),)).state
        assert float(state) == pytest.approx(2.0)

    def test_loss_gradient_through_explicit_dependence(self) -> None:
        theta = _scalar(1.0)
        (state,) = _method().solve(_affine(0.5), (theta,)).state
        loss = state * state + 3.0 * theta
        loss.backward()
        # d/dtheta (x*^2 + 3 theta) with x* = 2 theta
        assert _as_float(theta.grad) == pytest.approx(2.0 * 2.0 * 2.0 + 3.0)


class TestDiagnostics:
    """Iteration reports describe forward and backward solves."""

    def test_forward_report_records_convergence(self) -> None:
        result = _method().solve(_affine(0.5), (_scalar(1.0),))
        report = result.diagnostics.forward
        assert report.converged
        assert report.iterations > 1
        assert report.scaled_residual <= 1.0
        assert result.diagnostics.backward is None

    def test_backward_report_is_filled_by_backward(self) -> None:
        result = _method().solve(_affine(0.5), (_scalar(1.0),))
        result.state[0].backward()
        report = result.diagnostics.backward
        assert report is not None
        assert report.converged

    def test_iteration_count_grows_with_contraction(self) -> None:
        fast = _method().solve(_affine(0.1), (_scalar(1.0),))
        slow = _method().solve(_affine(0.9), (_scalar(1.0),))
        assert (
            slow.diagnostics.forward.iterations
            > fast.diagnostics.forward.iterations
        )

    def test_no_graph_without_differentiable_parameters(self) -> None:
        problem = _affine(0.5)
        result = _method().solve(problem, (_scalar(1.0, grad=False),))
        assert not result.state[0].requires_grad
        assert result.diagnostics.backward is None

    def test_no_graph_under_no_grad(self) -> None:
        with torch.no_grad():
            result = _method().solve(_affine(0.5), (_scalar(1.0),))
        assert not result.state[0].requires_grad

    def test_inference_mode_gives_plain_tensors(self) -> None:
        with torch.inference_mode():
            result = _method().solve(_affine(0.5), (_scalar(1.0),))
        assert not result.state[0].requires_grad
        assert not result.state[0].is_inference()

    def test_forward_does_not_record_a_trajectory(self) -> None:
        recorded: list[bool] = []

        def step(state: TensorState, params: TensorState) -> TensorState:
            recorded.append(torch.is_grad_enabled())
            return (0.5 * state[0] + params[0],)

        problem = _Map(step, lambda params: (torch.zeros_like(params[0]),))
        _method().solve(problem, (_scalar(1.0),))
        assert recorded
        assert not any(recorded)

    def test_backward_replays_one_iteration_graph(self) -> None:
        problem = _affine(0.5)
        result = _method().solve(problem, (_scalar(1.0),))
        forward_calls = problem.calls
        result.state[0].backward()
        assert problem.calls == forward_calls + 1


class TestDevices:
    """CPU and CUDA reach the same fixed point."""

    @pytest.mark.gpu
    def test_matches_cuda(self) -> None:
        def run(theta: Tensor) -> Tensor:
            a = torch.tensor(
                [[0.2, 0.1], [-0.3, 0.4]], dtype=DTYPE, device=theta.device
            )
            problem = _Map(
                lambda state, params: (a @ state[0] + params[0],),
                lambda params: (torch.zeros_like(params[0]),),
            )
            return _method().solve(problem, (theta,)).state[0]

        assert_matches_cuda(
            run, torch.tensor([0.4, -0.9], dtype=DTYPE), rtol=1e-9, atol=1e-9
        )
