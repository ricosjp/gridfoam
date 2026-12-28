"""Recover the lid speed of a Stokes cavity from a near-lid velocity probe.

The moving-wall Dirichlet value is a tensor. SIMPLE is
differentiated through the executed iterations with autograd.

Run from the repository root:

    uv run python -m examples.optimize.lid_velocity.run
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
_GUESS = 0.25
_ITERS = 8
_PROBE = probe("U", (0.02, 0.07, 0.0), (0.08, 0.1, 0.01))


def main() -> None:
    """Match a synthetic near-lid ``U_x`` by moving the lid speed."""
    fit_probe(
        _forward,
        _PLOT,
        label="U_lid",
        observation="near-lid Ux",
        initial=_GUESS,
        truth=_TRUTH,
        steps=28,
        lr=1.0,
    )


def _forward(speed: Tensor) -> Tensor:
    """Near-lid mean ``U_x`` for a scalar lid speed."""
    ux = solve(
        _CASE,
        _PROBE,
        iterations=_ITERS,
        dirichlet={VELOCITY: {"domain:yPlus": x_velocity(speed)}},
    )
    return ux[0]


if __name__ == "__main__":
    main()
