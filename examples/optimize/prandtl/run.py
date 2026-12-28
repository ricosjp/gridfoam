"""Recover the Prandtl number from a forced-convection temperature probe.

The temperature Laplacian is scaled by ``Pr_case / Pr``. With
fixed inlet speed and floor/ceiling temperatures, a mid-channel probe
responds to ``Pr``. The optimizer steps ``log(Pr)`` so the update stays
well-scaled for a positive coefficient.

Run from the repository root:

    uv run python -m examples.optimize.prandtl.run
"""

from __future__ import annotations

from pathlib import Path

from examples.optimize._common import fit_probe, probe, solve
from torch import Tensor

_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "history.png"
_TRUTH = 1.0
_GUESS = 0.25
_ITERS = 10
_PROBE = probe("T", (0.55, 0.08, 0.0), (0.9, 0.12, 0.1))


def main() -> None:
    """Match a synthetic mid-channel ``T`` by moving ``Pr``."""
    fit_probe(
        _forward,
        _PLOT,
        label="Pr",
        observation="mid-channel T",
        initial=_GUESS,
        truth=_TRUTH,
        steps=12,
        lr=25.0,
        log_scale=True,
    )


def _forward(pr: Tensor) -> Tensor:
    """Mid-channel mean ``T`` for a scalar Prandtl number."""
    return solve(_CASE, _PROBE, iterations=_ITERS, pr=pr)


if __name__ == "__main__":
    main()
