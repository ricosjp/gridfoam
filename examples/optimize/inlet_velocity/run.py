"""Recover a uniform inlet speed from a downstream velocity probe.

The inlet Dirichlet value is a tensor. Walls are
no-slip, so the probe speed is below the inlet speed; the map is still
monotone for this Stokes channel.

Run from the repository root:

    uv run python examples/optimize/inlet_velocity/run.py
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

from gridfoam.meta.field_names import VELOCITY  # noqa: E402

_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "history.png"
_TRUTH = 1.0
_GUESS = 0.35
_TOLERANCE = 0.005  # relative error allowed in the recovered value
_ITERS = 8
_PROBE = probe("U", (0.6, 0.05, 0.0), (0.95, 0.15, 0.1))


def main() -> None:
    """Match a synthetic downstream ``U_x`` by moving the inlet speed."""
    if not _CASE.is_file():
        raise SystemExit("run from the repository root")
    target = _observe(_TRUTH)
    print(f"target downstream Ux = {float(target):.4f}")
    speed = nn.Parameter(torch.tensor(_GUESS, dtype=torch.float64))

    def loss_fn() -> Tensor:
        predicted = _forward(speed)
        return (predicted - target).square()

    history = fit(speed, loss_fn, steps=10, lr=0.4, label="U_inlet")
    plot_history(history, _PLOT, "U_inlet")
    recovered = float(speed.detach())
    print(f"recovered U_inlet = {recovered:.4f}  (truth {_TRUTH})")
    if abs(recovered - _TRUTH) > _TOLERANCE * _TRUTH:
        raise SystemExit("inlet velocity did not recover the inlet speed")


def _observe(value: float) -> Tensor:
    """Synthetic probe from the true inlet speed."""
    with torch.no_grad():
        return _forward(torch.tensor(value, dtype=torch.float64)).detach()


def _forward(speed: Tensor) -> Tensor:
    """Downstream mean ``U_x`` for a scalar inlet speed."""
    velocity = torch.stack([speed, speed.new_zeros(()), speed.new_zeros(())])
    ux = solve(
        _CASE,
        _PROBE,
        iterations=_ITERS,
        dirichlet={VELOCITY: {"domain:xMinus": velocity}},
    )
    return ux[0]


if __name__ == "__main__":
    main()
