"""Iteration control and convergence records."""

from __future__ import annotations

import math

import pytest
import torch

from gridfoam.adjoint import (
    AdjointConvergenceError,
    AdjointDiagnostics,
    AdjointResult,
    IterationControl,
    IterationReport,
)

DTYPE = torch.float64


def _vector(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=DTYPE)


class TestErrorHandling:
    """Invalid limits and inconsistent states are rejected."""

    @pytest.mark.parametrize("limit", [0, -3, 1.5, True, "10"], ids=repr)
    def test_max_iterations_must_be_a_positive_integer(
        self, limit: object
    ) -> None:
        with pytest.raises(ValueError, match="positive integer"):
            IterationControl(max_iterations=limit)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("atol", "rtol"),
        [
            (-1e-9, 1e-7),
            (1e-9, -1e-7),
            (math.nan, 1e-7),
            (1e-9, math.inf),
        ],
        ids=["negative-atol", "negative-rtol", "nan", "inf"],
    )
    def test_tolerances_must_be_finite_and_nonnegative(
        self, atol: float, rtol: float
    ) -> None:
        with pytest.raises(ValueError, match="finite and nonnegative"):
            IterationControl(atol=atol, rtol=rtol)

    def test_a_positive_tolerance_is_required(self) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            IterationControl(atol=0.0, rtol=0.0)

    @pytest.mark.parametrize(
        ("previous", "current"),
        [
            ((), ()),
            ((_vector(1.0),), (_vector(1.0), _vector(1.0))),
            ((_vector(1.0),), (_vector(1.0, 2.0),)),
            ((_vector(1.0),), (_vector(1.0).float(),)),
        ],
        ids=["empty", "length", "shape", "dtype"],
    )
    def test_check_rejects_a_changed_layout(
        self,
        previous: tuple[torch.Tensor, ...],
        current: tuple[torch.Tensor, ...],
    ) -> None:
        with pytest.raises(ValueError, match="layout changed"):
            IterationControl().check(previous, current, 1)

    @pytest.mark.parametrize("bad", [math.nan, math.inf])
    def test_check_rejects_nonfinite_values(self, bad: float) -> None:
        with pytest.raises(FloatingPointError):
            IterationControl().check((_vector(1.0),), (_vector(bad),), 1)


class TestCheck:
    """Convergence is judged per block with absolute and relative scales."""

    def test_defaults(self) -> None:
        control = IterationControl()
        assert control.max_iterations == 1000
        assert control.atol == 1e-9
        assert control.rtol == 1e-7

    def test_identical_states_converge_with_zero_residual(self) -> None:
        report = IterationControl().check(
            (_vector(1.0, 2.0),), (_vector(1.0, 2.0),), 4
        )
        assert report.converged
        assert report.iterations == 4
        assert report.residuals == (0.0,)
        assert report.scaled_residual == 0.0

    def test_residual_is_the_infinity_norm_of_the_update(self) -> None:
        control = IterationControl(atol=1.0, rtol=0.0)
        report = control.check((_vector(1.0, 5.0),), (_vector(1.5, 3.0),), 1)
        assert report.residuals == (2.0,)
        assert report.scaled_residual == pytest.approx(2.0)
        assert not report.converged

    @pytest.mark.parametrize(
        ("delta", "converged"),
        [(0.5, True), (1.0, True), (1.5, False)],
    )
    def test_threshold_is_the_tolerance_scale(
        self, delta: float, converged: bool
    ) -> None:
        control = IterationControl(atol=1.0, rtol=0.0)
        report = control.check((_vector(0.0),), (_vector(delta),), 1)
        assert report.converged is converged

    def test_relative_tolerance_scales_with_the_state(self) -> None:
        control = IterationControl(atol=0.0, rtol=1e-3)
        small = control.check((_vector(1.0),), (_vector(1.5),), 1)
        large = control.check((_vector(1e3),), (_vector(1e3 + 0.5),), 1)
        assert not small.converged
        assert large.converged
        assert large.scaled_residual == pytest.approx(0.5 / (1e-3 * 1000.5))

    def test_slowest_block_decides(self) -> None:
        control = IterationControl(atol=1.0, rtol=0.0)
        report = control.check(
            (_vector(0.0), _vector(0.0)),
            (_vector(0.1), _vector(3.0)),
            1,
        )
        assert report.residuals == pytest.approx((0.1, 3.0))
        assert report.scaled_residual == pytest.approx(3.0)
        assert not report.converged

    def test_empty_blocks_do_not_contribute(self) -> None:
        control = IterationControl(atol=1.0, rtol=0.0)
        report = control.check(
            (torch.zeros(0, dtype=DTYPE), _vector(1.0)),
            (torch.zeros(0, dtype=DTYPE), _vector(1.0)),
            2,
        )
        assert report.residuals == (0.0, 0.0)
        assert report.converged

    def test_inputs_keep_their_autograd_graph(self) -> None:
        leaf = _vector(1.0).requires_grad_()
        current = leaf * 2.0
        IterationControl().check((leaf,), (current,), 1)
        assert current.requires_grad
        current.sum().backward()
        assert leaf.grad is not None


class TestRecords:
    """Failure and diagnostic records carry their reports."""

    def test_convergence_error_names_the_stage(self) -> None:
        report = IterationReport(12, False, (0.5,), 4.25)
        error = AdjointConvergenceError("forward fixed point", report)
        assert error.stage == "forward fixed point"
        assert error.report is report
        message = str(error)
        assert "forward fixed point" in message
        assert "12 iterations" in message
        assert "4.25" in message

    def test_convergence_error_is_a_runtime_error(self) -> None:
        report = IterationReport(1, False, (), math.inf)
        with pytest.raises(RuntimeError):
            raise AdjointConvergenceError("stage", report)

    def test_backward_report_is_initially_absent(self) -> None:
        forward = IterationReport(3, True, (0.0,), 0.0)
        diagnostics = AdjointDiagnostics(forward)
        assert diagnostics.forward is forward
        assert diagnostics.backward is None

    def test_diagnostics_accept_a_later_backward_report(self) -> None:
        diagnostics = AdjointDiagnostics(IterationReport(3, True, (0.0,), 0.0))
        backward = IterationReport(5, True, (0.0,), 0.0)
        diagnostics.backward = backward
        assert diagnostics.backward is backward

    def test_result_pairs_state_with_diagnostics(self) -> None:
        state = (_vector(1.0),)
        diagnostics = AdjointDiagnostics(IterationReport(1, True, (0.0,), 0.0))
        result = AdjointResult(state, diagnostics)
        assert result.state is state
        assert result.diagnostics is diagnostics
