"""Recover the Prandtl number from a forced-convection temperature probe.

The temperature Laplacian is scaled by ``Pr_case / Pr``. With
fixed inlet speed and floor/ceiling temperatures, a mid-channel probe
responds to ``Pr``. The optimiser steps ``log(Pr)`` so the update stays
well-scaled for a positive coefficient.

Run from the repository root:

    uv run python examples/optimize/prandtl/run.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
from torch import Tensor, nn

_OPTIMIZE = Path(__file__).resolve().parents[3]
if str(_OPTIMIZE) not in sys.path:
    sys.path.insert(0, str(_OPTIMIZE))
from examples.optimize._common import fit, plot_history, probe, solve  # noqa: E402

_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "history.png"
_TRUTH = 1.0
_GUESS = 0.25
_TOLERANCE = 0.005  # relative error allowed in the recovered value
_ITERS = 10
_PROBE = probe("T", (0.55, 0.08, 0.0), (0.9, 0.12, 0.1))


def main() -> None:
    """Match a synthetic mid-channel ``T`` by moving ``Pr``."""
    if not _CASE.is_file():
        raise SystemExit("run from the repository root")
    target = _observe(_TRUTH)
    print(f"target mid-channel T = {float(target):.4f}")
    log_pr = nn.Parameter(torch.tensor(math.log(_GUESS), dtype=torch.float64))

    def loss_fn() -> Tensor:
        predicted = _forward(log_pr.exp())
        return (predicted - target).square()

    history = fit(
        log_pr,
        loss_fn,
        steps=12,
        lr=25.0,
        label="Pr",
        value_fn=lambda p: p.exp(),
    )
    plot_history(history, _PLOT, "Pr")
    recovered = float(log_pr.detach().exp())
    print(f"recovered Pr = {recovered:.4f}  (truth {_TRUTH})")
    if abs(recovered - _TRUTH) > _TOLERANCE * _TRUTH:
        raise SystemExit("Prandtl number did not recover the true Pr")


def _observe(value: float) -> Tensor:
    """Synthetic probe from the true Prandtl number."""
    with torch.no_grad():
        return _forward(torch.tensor(value, dtype=torch.float64)).detach()


def _forward(pr: Tensor) -> Tensor:
    """Mid-channel mean ``T`` for a scalar Prandtl number."""
    return solve(_CASE, _PROBE, iterations=_ITERS, pr=pr)


if __name__ == "__main__":
    main()
