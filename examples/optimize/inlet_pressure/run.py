"""Recover inlet pressure from a pressure-driven channel probe.

Complements ``inlet_velocity``: here the free Dirichlet value is
pressure on ``domain:xMinus`` while velocity is zero-gradient at the ends.
With fixed ``nu``, centerline speed rises nearly linearly with
``Delta p``.

Run from the repository root:

    uv run python -m examples.optimize.inlet_pressure.run
"""

from __future__ import annotations

from pathlib import Path

from examples.optimize._common import fit_probe, probe, solve
from torch import Tensor

from gridfoam.meta.field_names import PRESSURE

_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "history.png"
_TRUTH = 1.0
_GUESS = 0.3
_ITERS = 12
_PROBE = probe("U", (0.4, 0.08, 0.0), (0.7, 0.12, 0.1))


def main() -> None:
    """Match a synthetic centerline ``U_x`` by moving inlet pressure."""
    fit_probe(
        _forward,
        _PLOT,
        label="p_inlet",
        observation="centerline Ux",
        initial=_GUESS,
        truth=_TRUTH,
        steps=12,
        lr=28.0,
    )


def _forward(pressure: Tensor) -> Tensor:
    """Centerline mean ``U_x`` for a scalar inlet pressure."""
    ux = solve(
        _CASE,
        _PROBE,
        iterations=_ITERS,
        dirichlet={PRESSURE: {"domain:xMinus": pressure}},
    )
    return ux[0]


if __name__ == "__main__":
    main()
