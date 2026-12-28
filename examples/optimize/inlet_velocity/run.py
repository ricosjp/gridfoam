"""Recover a uniform inlet speed from a downstream velocity probe.

The inlet Dirichlet value is a tensor. Walls are
no-slip, so the probe speed is below the inlet speed; the map is still
monotone for this Stokes channel.

Run from the repository root:

    uv run python -m examples.optimize.inlet_velocity.run
"""

from __future__ import annotations

from pathlib import Path

from examples.optimize._common import fit_probe, probe, solve, x_velocity
from torch import Tensor

from gridfoam.meta.field_names import VELOCITY

_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "history.png"
_TRUTH = 1.0
_GUESS = 0.35
_ITERS = 8
_PROBE = probe("U", (0.6, 0.05, 0.0), (0.95, 0.15, 0.1))


def main() -> None:
    """Match a synthetic downstream ``U_x`` by moving the inlet speed."""
    fit_probe(
        _forward,
        _PLOT,
        label="U_inlet",
        observation="downstream Ux",
        initial=_GUESS,
        truth=_TRUTH,
        steps=10,
        lr=0.4,
    )


def _forward(speed: Tensor) -> Tensor:
    """Downstream mean ``U_x`` for a scalar inlet speed."""
    ux = solve(
        _CASE,
        _PROBE,
        iterations=_ITERS,
        dirichlet={VELOCITY: {"domain:xMinus": x_velocity(speed)}},
    )
    return ux[0]


if __name__ == "__main__":
    main()
