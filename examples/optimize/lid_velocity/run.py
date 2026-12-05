"""Recover the lid speed of a Stokes cavity from a near-lid velocity probe.

The moving-wall Dirichlet value is a tensor. SIMPLE is
differentiated through the executed iterations with autograd.

Run from the repository root:

    uv run python examples/optimize/lid_velocity/run.py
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
_GUESS = 0.25
_TOLERANCE = 0.005  # relative error allowed in the recovered value
_ITERS = 8
_PROBE = probe("U", (0.02, 0.07, 0.0), (0.08, 0.1, 0.01))


def main() -> None:
    """Match a synthetic near-lid ``U_x`` by moving the lid speed."""
    if not _CASE.is_file():
        raise SystemExit("run from the repository root")
    target = _observe(_TRUTH)
    print(f"target near-lid Ux = {float(target):.4f}")
    speed = nn.Parameter(torch.tensor(_GUESS, dtype=torch.float64))

    def loss_fn() -> Tensor:
        predicted = _forward(speed)
        return (predicted - target).square()

    history = fit(speed, loss_fn, steps=28, lr=1.0, label="U_lid")
    plot_history(history, _PLOT, "U_lid")
    recovered = float(speed.detach())
    print(f"recovered U_lid = {recovered:.4f}  (truth {_TRUTH})")
    if abs(recovered - _TRUTH) > _TOLERANCE * _TRUTH:
        raise SystemExit("lid velocity did not recover the moving-wall speed")


def _observe(value: float) -> Tensor:
    """Synthetic probe from the true lid speed."""
    with torch.no_grad():
        return _forward(torch.tensor(value, dtype=torch.float64)).detach()


def _forward(speed: Tensor) -> Tensor:
    """Near-lid mean ``U_x`` for a scalar lid speed."""
    velocity = torch.stack([speed, speed.new_zeros(()), speed.new_zeros(())])
    ux = solve(
        _CASE,
        _PROBE,
        iterations=_ITERS,
        dirichlet={VELOCITY: {"domain:yPlus": velocity}},
    )
    return ux[0]


if __name__ == "__main__":
    main()
