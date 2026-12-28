"""Recover the hot-wall temperature from a mid-slab probe.

The shared solve helper installs the Dirichlet value
and differentiates the executed SIMPLE/temperature iterations with autograd.
At convergence the slab solves Laplace's equation ``T = T_hot * y``.

Run from the repository root:

    uv run python -m examples.optimize.wall_temperature.run
"""

from __future__ import annotations

from pathlib import Path

import torch
from examples.optimize._common import fit_probe, probe, solve

from gridfoam.meta.field_names import TEMPERATURE

_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "history.png"
_TRUTH = 0.8
_GUESS = 0.2
_ITERS = 3
_PROBE = probe("T", (0.0, 0.45, 0.0), (0.1, 0.55, 0.1))


def main() -> None:
    """Fit the hot-wall value to a synthetic mid-plane temperature."""
    fit_probe(
        _forward,
        _PLOT,
        label="T_hot",
        observation="mid-plane T",
        initial=_GUESS,
        truth=_TRUTH,
        steps=12,
        lr=1.0,
    )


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
