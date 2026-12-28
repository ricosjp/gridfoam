"""Recover kinematic viscosity from a pressure-driven channel probe.

Unlike the Dirichlet examples, the free parameter is a transport
coefficient by scaling the case viscosity. Fixed inlet and
outlet pressures make the centerline speed fall as ``nu`` rises
(plane Poiseuille). The optimizer steps ``log(nu)`` so the update stays
well-scaled while ``U ~ 1/nu``.

Run from the repository root:

    uv run python -m examples.optimize.viscosity.run
"""

from __future__ import annotations

from pathlib import Path

from examples.optimize._common import fit_probe, probe, solve
from torch import Tensor

_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "history.png"
_TRUTH = 0.05
_GUESS = 0.18
_ITERS = 12
_PROBE = probe("U", (0.4, 0.08, 0.0), (0.7, 0.12, 0.1))


def main() -> None:
    """Match a synthetic centerline ``U_x`` by moving ``nu``."""
    fit_probe(
        _forward,
        _PLOT,
        label="nu",
        observation="centerline Ux",
        initial=_GUESS,
        truth=_TRUTH,
        steps=14,
        lr=45.0,
        log_scale=True,
    )


def _forward(nu: Tensor) -> Tensor:
    """Centerline mean ``U_x`` for a scalar kinematic viscosity."""
    ux = solve(_CASE, _PROBE, iterations=_ITERS, nu=nu)
    return ux[0]


if __name__ == "__main__":
    main()
