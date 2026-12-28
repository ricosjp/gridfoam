"""Iteration records of an adjoint solve."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from gridfoam.adjoint.state import TensorState


@dataclass(frozen=True)
class IterationControl:
    """Set stopping tolerances for a SIMPLE or fixed-point adjoint iteration.

    For each tensor block, compare the largest absolute change with
    ``atol + rtol * max(norm(previous), norm(current))`` using infinity
    norms. Every block must satisfy its tolerance.

    Attributes
    ----------
    max_iterations : int
        Maximum number of updates allowed in the solve. Must be positive.
    atol : float
        Absolute tolerance on each block, including blocks close to zero.
    rtol : float
        Relative tolerance on each block. Both tolerances must be finite
        and nonnegative, with at least one positive.

    Examples
    --------
    Check a single update with an absolute tolerance of 0.01.

    >>> import torch
    >>> from gridfoam.adjoint import IterationControl
    >>> control = IterationControl(atol=0.01, rtol=0.0)
    >>> before = (torch.tensor([1.0]),)
    >>> after = (torch.tensor([1.005]),)
    >>> control.check(before, after, iteration=1).converged
    True
    """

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
        """Check whether every tensor block meets its stopping tolerance.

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
            Residuals and convergence status. The input tensors retain
            their autograd history.

        Raises
        ------
        ValueError
            The previous state is empty, or the states differ in length,
            shape, dtype, or device.
        FloatingPointError
            A residual or tolerance scale is non-finite.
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
    """Inspect convergence of a single fixed-point update.

    Attributes
    ----------
    iterations : int
        Number of updates performed so far.
    converged : bool
        True when ``scaled_residual`` is at most 1.
    residuals : tuple of float
        Infinity norm of the change in each tensor, in state order.
    scaled_residual : float
        Largest ratio of a block's residual to its tolerance. A value
        of 2 means the worst block changed by twice the allowed amount.
    """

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
    """Track convergence of the forward and backward solves.

    Attributes
    ----------
    forward : IterationReport
        Final residuals of the converged forward iteration.
    backward : IterationReport or None
        Report from the most recent backward adjoint, initially ``None``.
    """

    forward: IterationReport
    backward: IterationReport | None = None


@dataclass(frozen=True)
class AdjointResult:
    """Inspect the converged state and the associated adjoint reports.

    Attributes
    ----------
    state : TensorState
        Converged tensors connected to differentiable parameters when
        gradient recording is enabled.
    diagnostics : AdjointDiagnostics
        Reports updated as the forward and backward solves complete.
    """

    state: TensorState
    diagnostics: AdjointDiagnostics
