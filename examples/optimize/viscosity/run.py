"""Recover kinematic viscosity from a pressure-driven channel probe.

Unlike the Dirichlet examples, the free parameter is a transport
coefficient by scaling the case viscosity. Fixed inlet and
outlet pressures make the centreline speed fall as ``nu`` rises
(plane Poiseuille). The optimiser steps ``log(nu)`` so the update stays
well-scaled while ``U ~ 1/nu``.

Run from the repository root:

    uv run python examples/optimize/viscosity/run.py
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
_TRUTH = 0.05
_GUESS = 0.18
_TOLERANCE = 0.005  # relative error allowed in the recovered value
_ITERS = 12
_PROBE = probe("U", (0.4, 0.08, 0.0), (0.7, 0.12, 0.1))


def main() -> None:
    """Match a synthetic centreline ``U_x`` by moving ``nu``."""
    if not _CASE.is_file():
        raise SystemExit("run from the repository root")
    target = _observe(_TRUTH)
    print(f"target centreline Ux = {float(target):.4f}")
    log_nu = nn.Parameter(torch.tensor(math.log(_GUESS), dtype=torch.float64))

    def loss_fn() -> Tensor:
        predicted = _forward(log_nu.exp())
        return (predicted - target).square()

    history = fit(
        log_nu,
        loss_fn,
        steps=14,
        lr=45.0,
        label="nu",
        value_fn=lambda p: p.exp(),
    )
    plot_history(history, _PLOT, "nu")
    recovered = float(log_nu.detach().exp())
    print(f"recovered nu = {recovered:.4f}  (truth {_TRUTH})")
    if abs(recovered - _TRUTH) > _TOLERANCE * _TRUTH:
        raise SystemExit("viscosity did not recover the true nu")


def _observe(value: float) -> Tensor:
    """Synthetic probe from the true viscosity."""
    with torch.no_grad():
        return _forward(torch.tensor(value, dtype=torch.float64)).detach()


def _forward(nu: Tensor) -> Tensor:
    """Centreline mean ``U_x`` for a scalar kinematic viscosity."""
    ux = solve(_CASE, _PROBE, iterations=_ITERS, nu=nu)
    return ux[0]


if __name__ == "__main__":
    main()
