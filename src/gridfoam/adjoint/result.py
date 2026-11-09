"""Iteration records of an adjoint solve."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from gridfoam.adjoint.interfaces import TensorState


@dataclass(frozen=True)
class IterationControl:
    """Iteration limit and per-state-block infinity-norm tolerances."""

    max_iterations: int = 1000
    atol: float = 1e-9
    rtol: float = 1e-7

    def __post_init__(self) -> None:
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        if not all(math.isfinite(v) and v >= 0 for v in (self.atol, self.rtol)):
            raise ValueError(
                "iteration tolerances must be finite and nonnegative"
            )
        if self.atol == self.rtol == 0:
            raise ValueError(
                "at least one iteration tolerance must be positive"
            )

    @torch.no_grad()
    def check(
        self, previous: TensorState, current: TensorState, iteration: int
    ) -> IterationReport:
        """Measure an update without detaching the caller's state tensors.

        Parameters
        ----------
        previous : TensorState
            State before the update.
        current : TensorState
            State after the update.
        iteration : int
            One-based index of the iteration being measured.

        Returns
        -------
        IterationReport
            Residual of this update, leaving the input tensors attached.

        Raises
        ------
        ValueError
            The previous state is empty, or the states differ in length,
            shape, dtype, or device.
        """
        if (
            not previous
            or len(current) != len(previous)
            or any(
                (a.shape, a.dtype, a.device) != (b.shape, b.dtype, b.device)
                for a, b in zip(previous, current, strict=True)
            )
        ):
            raise ValueError("state layout changed during iteration")
        residuals = tuple(
            _norm(b - a) for a, b in zip(previous, current, strict=True)
        )
        scales = tuple(
            self.atol + self.rtol * max(_norm(a), _norm(b))
            for a, b in zip(previous, current, strict=True)
        )
        if not all(math.isfinite(v) for v in (*residuals, *scales)):
            raise FloatingPointError("nonfinite state or residual")
        scaled = max(
            0.0 if residual == 0 else residual / scale
            for residual, scale in zip(residuals, scales, strict=True)
        )
        return IterationReport(iteration, scaled <= 1.0, residuals, scaled)


def _norm(value: Tensor) -> float:
    return 0.0 if value.numel() == 0 else float(value.abs().max().item())


@dataclass(frozen=True)
class IterationReport:
    """Convergence of the actual fixed-point residual, by tensor block."""

    iterations: int
    converged: bool
    residuals: tuple[float, ...]
    scaled_residual: float


class AdjointConvergenceError(RuntimeError):
    """A primal or adjoint iteration failed its residual tolerance."""

    def __init__(self, stage: str, report: IterationReport) -> None:
        self.stage = stage
        self.report = report
        super().__init__(
            f"{stage} did not converge after {report.iterations} iterations "
            f"(scaled residual {report.scaled_residual:.6g}; required <= 1)"
        )


@dataclass
class AdjointDiagnostics:
    """Forward report and the report from the most recent backward call."""

    forward: IterationReport
    backward: IterationReport | None = None


@dataclass(frozen=True)
class AdjointResult:
    """Converged tensors connected to parameters by an adjoint backward."""

    state: TensorState
    diagnostics: AdjointDiagnostics
