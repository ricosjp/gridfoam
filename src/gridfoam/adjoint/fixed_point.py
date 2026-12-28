"""Matrix-free fixed-point adjoints with one iteration graph in backward.

For x = F(x, theta), solve lambda = dL/dx + F_x.T @ lambda, then return
F_theta.T @ lambda. An objective's explicit theta dependence is handled
by normal PyTorch autograd outside this solve. This is the derivative of
the converged fixed point, not of a prescribed finite iteration sequence.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import cast, final, override

import torch
from torch.autograd.function import FunctionCtx

from gridfoam.adjoint.interfaces import (
    IAdjointMethod,
    IAdjointProblem,
    IFixedPointProblem,
    TensorState,
)
from gridfoam.adjoint.result import (
    AdjointConvergenceError,
    AdjointDiagnostics,
    AdjointResult,
    IterationControl,
    IterationReport,
)


@final
class FixedPointAdjoint(IAdjointMethod):
    """Differentiate a converged steady solution with respect to its parameters.

    The forward solve runs without recording the trajectory. Backward
    replays one update and repeatedly applies its vector-Jacobian product.
    The linearized iteration must converge. This method supports first-order
    derivatives on a fixed grid. If either solve reaches its iteration
    limit, ``AdjointConvergenceError`` identifies the failed stage and
    carries its final report.

    Parameters
    ----------
    forward : IterationControl, optional
        Stopping rule for the forward fixed-point iteration.
    backward : IterationControl, optional
        Stopping rule for the adjoint iteration. Each omitted control
        defaults to ``IterationControl()``.
    """

    def __init__(
        self,
        *,
        forward: IterationControl | None = None,
        backward: IterationControl | None = None,
    ) -> None:
        self.forward = forward or IterationControl()
        self.backward = backward or IterationControl()

    @override
    def solve(
        self, problem: IAdjointProblem, parameters: TensorState
    ) -> AdjointResult:
        if not isinstance(problem, IFixedPointProblem):
            raise TypeError("FixedPointAdjoint requires a fixed-point problem")
        if any(not value.is_floating_point() for value in parameters):
            raise ValueError(
                "adjoint parameters must be floating-point tensors"
            )
        # A prediction may populate geometry/addressing caches that a later
        # training solve reuses. Keep them ordinary tensors even when the
        # caller uses inference_mode; the trajectory still records no graph.
        with torch.inference_mode(False), torch.no_grad():
            initial = problem.initial_state(parameters)
            if not initial or any(
                not value.is_floating_point() for value in initial
            ):
                raise ValueError(
                    "state must be a nonempty tuple of floating tensors"
                )
            converged, report = _iterate(
                lambda state: problem.step(state, parameters),
                initial,
                self.forward,
                "forward fixed point",
            )
        diagnostics = AdjointDiagnostics(report)
        if torch.is_grad_enabled() and any(
            value.requires_grad for value in parameters
        ):
            converged = _attach(
                problem, parameters, converged, self.backward, diagnostics
            )
        return AdjointResult(converged, diagnostics)


def _iterate(
    update: Callable[[TensorState], TensorState],
    initial: TensorState,
    control: IterationControl,
    stage: str,
) -> tuple[TensorState, IterationReport]:
    state = tuple(value.detach() for value in initial)
    report = IterationReport(0, False, (), math.inf)
    for iteration in range(1, control.max_iterations + 1):
        next_state = update(state)
        report = control.check(state, next_state, iteration)
        state = tuple(value.detach() for value in next_state)
        if report.converged:
            return state, report
    raise AdjointConvergenceError(stage, report)


def _vjp(
    outputs: TensorState, inputs: TensorState, weights: TensorState
) -> TensorState:
    active = [
        (value, weight)
        for value, weight in zip(outputs, weights, strict=True)
        if value.requires_grad
    ]
    if not active or not inputs:
        return tuple(torch.zeros_like(value) for value in inputs)
    derivatives = torch.autograd.grad(
        tuple(value for value, _ in active),
        inputs,
        grad_outputs=tuple(weight for _, weight in active),
        allow_unused=True,
        retain_graph=True,
    )
    return tuple(
        torch.zeros_like(value) if derivative is None else derivative
        for value, derivative in zip(inputs, derivatives, strict=True)
    )


def _attach(
    problem: IFixedPointProblem,
    parameters: TensorState,
    converged: TensorState,
    control: IterationControl,
    diagnostics: AdjointDiagnostics,
) -> TensorState:
    n_parameters = len(parameters)

    class _ImplicitFixedPoint(torch.autograd.Function):
        @staticmethod
        @override
        def forward(ctx: FunctionCtx, *inputs: torch.Tensor) -> TensorState:
            ctx.save_for_backward(*inputs)
            return tuple(value.clone() for value in inputs[n_parameters:])

        @staticmethod
        @override
        def backward(
            ctx: FunctionCtx, *weights: torch.Tensor
        ) -> tuple[torch.Tensor | None, ...]:
            if torch.is_grad_enabled():
                raise NotImplementedError(
                    "fixed-point adjoints support first derivatives only"
                )
            saved = cast(_SavedContext, ctx).saved_tensors
            params = tuple(
                value.detach().requires_grad_(True)
                for value in saved[:n_parameters]
            )
            state = tuple(
                value.detach().requires_grad_(True)
                for value in saved[n_parameters:]
            )
            with torch.enable_grad():
                outputs = problem.step(state, params)

            def update(lam: TensorState) -> TensorState:
                return tuple(
                    rhs + value
                    for rhs, value in zip(
                        weights, _vjp(outputs, state, lam), strict=True
                    )
                )

            with torch.no_grad():
                lam, report = _iterate(
                    update,
                    tuple(torch.zeros_like(value) for value in state),
                    control,
                    "adjoint fixed point",
                )
                diagnostics.backward = report
                gradients = _vjp(outputs, params, lam)
            return (*gradients, *((None,) * len(state)))

    return cast(TensorState, _ImplicitFixedPoint.apply(*parameters, *converged))


class _SavedContext:
    saved_tensors: TensorState
