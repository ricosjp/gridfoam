"""Recover inlet pressure from a pressure-driven channel probe.

Complements ``inlet_velocity``: here the free Dirichlet value is
pressure on ``domain:xMinus`` while velocity is zero-gradient at the ends.
With fixed ``nu``, centreline speed rises nearly linearly with
``Delta p``.

Run from the repository root:

    uv run python examples/optimize/inlet_pressure/run.py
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

from gridfoam.meta.field_names import PRESSURE  # noqa: E402

_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "history.png"
_TRUTH = 1.0
_GUESS = 0.3
_TOLERANCE = 0.005  # relative error allowed in the recovered value
_ITERS = 12
_PROBE = probe("U", (0.4, 0.08, 0.0), (0.7, 0.12, 0.1))


def main() -> None:
    """Match a synthetic centreline ``U_x`` by moving inlet pressure."""
    if not _CASE.is_file():
        raise SystemExit("run from the repository root")
    target = _observe(_TRUTH)
    print(f"target centreline Ux = {float(target):.4f}")
    pressure = nn.Parameter(torch.tensor(_GUESS, dtype=torch.float64))

    def loss_fn() -> Tensor:
        predicted = _forward(pressure)
        return (predicted - target).square()

    history = fit(pressure, loss_fn, steps=12, lr=28.0, label="p_inlet")
    plot_history(history, _PLOT, "p_inlet")
    recovered = float(pressure.detach())
    print(f"recovered p_inlet = {recovered:.4f}  (truth {_TRUTH})")
    if abs(recovered - _TRUTH) > _TOLERANCE * _TRUTH:
        raise SystemExit("inlet pressure did not recover the true Delta p")


def _observe(value: float) -> Tensor:
    """Synthetic probe from the true inlet pressure."""
    with torch.no_grad():
        return _forward(torch.tensor(value, dtype=torch.float64)).detach()


def _forward(pressure: Tensor) -> Tensor:
    """Centreline mean ``U_x`` for a scalar inlet pressure."""
    ux = solve(
        _CASE,
        _PROBE,
        iterations=_ITERS,
        dirichlet={PRESSURE: {"domain:xMinus": pressure}},
    )
    return ux[0]


if __name__ == "__main__":
    main()
