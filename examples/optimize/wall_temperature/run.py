"""Recover the hot-wall temperature from a mid-slab probe.

The shared solve helper installs the Dirichlet value
and differentiates the executed SIMPLE/temperature iterations with autograd.
At convergence the slab solves Laplace's equation ``T = T_hot * y``.

Run from the repository root:

    uv run python examples/optimize/wall_temperature/run.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import Tensor, nn

_OPTIMIZE = Path(__file__).resolve().parents[3]
if str(_OPTIMIZE) not in sys.path:
    sys.path.insert(0, str(_OPTIMIZE))
from examples.optimize._common import fit, plot_history, probe, solve  # noqa: E402

from gridfoam.meta.field_names import TEMPERATURE  # noqa: E402

_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "history.png"
_TRUTH = 0.8
_GUESS = 0.2
_TOLERANCE = 0.005  # relative error allowed in the recovered value
_ITERS = 3
_PROBE = probe("T", (0.0, 0.45, 0.0), (0.1, 0.55, 0.1))


def main() -> None:
    """Fit the hot-wall value to a synthetic mid-plane temperature."""
    if not _CASE.is_file():
        raise SystemExit("run from the repository root")
    target = _observe(_TRUTH)
    print(f"target mid-plane T = {float(target):.4f}")
    wall = nn.Parameter(torch.tensor(_GUESS, dtype=torch.float64))

    def loss_fn() -> Tensor:
        predicted = _forward(wall)
        return (predicted - target).square()

    history = fit(wall, loss_fn, steps=12, lr=1.0, label="T_hot")
    plot_history(history, _PLOT, "T_hot")
    recovered = float(wall.detach())
    print(f"recovered T_hot = {recovered:.4f}  (truth {_TRUTH})")
    if abs(recovered - _TRUTH) > _TOLERANCE * _TRUTH:
        raise SystemExit("wall temperature did not recover the hot-wall value")


def _observe(value: float) -> torch.Tensor:
    """Synthetic probe from the true wall temperature."""
    with torch.no_grad():
        return _forward(torch.tensor(value, dtype=torch.float64)).detach()


def _forward(wall: torch.Tensor) -> torch.Tensor:
    """Mid-plane mean ``T`` for a scalar hot-wall Dirichlet value."""
    return solve(
        _CASE,
        _PROBE,
        iterations=_ITERS,
        dirichlet={TEMPERATURE: {"domain:yPlus": wall}},
    )


if __name__ == "__main__":
    main()
