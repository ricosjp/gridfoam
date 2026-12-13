"""Power-law plane Poiseuille flow.

``nu = k |strain|^(n-1)`` on ``y in [0, 1]``, with no-slip walls and a
constant pressure gradient ``G``.  The exact profile is

``u = n/(n+1) (G/k)^(1/n) (h^((n+1)/n) - |y-h|^((n+1)/n))``

with ``h = 1/2``.  This is the channel check used for generalized
Newtonian models in commercial solvers and in rheology.

Run from the repository root:

    uv run python -m verifications.analytical.power_law.run
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor
from verifications.analytical._generalized_newtonian import (
    GRADIENT,
    HALF,
    diagonal_pcg,
    plot_channel,
    solve_channel,
)

from gridfoam.meta.config import PowerLawTransportConfig
from gridfoam.meta.enums import LaplacianScheme, TransportModelType

_K = 0.2
_EXPONENT = 0.5
_ITERS = 500
_RELAX = 0.5
_TOLERANCE = 1.0e-8
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "profile.png"
_SCHEME = LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL


def main() -> None:
    """Iterate the lagged viscosity and write the profile."""
    y_coord, velocity, steps = _solve()
    exact = _exact(y_coord)
    error = float((velocity - exact).abs().max())
    print(f"steps {steps}, max |u - power law| = {error:.3e}")
    if error > 2e-2:
        raise SystemExit("power-law profile left the exact channel")
    plot_channel(
        y_coord,
        velocity,
        exact,
        f"Power-law Poiseuille, n = {_EXPONENT}",
        _PLOT,
    )
    print(_PLOT)


def _exact(y_coord: Tensor) -> Tensor:
    """Closed-form power-law channel velocity."""
    power = (_EXPONENT + 1.0) / _EXPONENT
    rate = (GRADIENT / _K) ** (1.0 / _EXPONENT)
    scale = _EXPONENT / (_EXPONENT + 1.0) * rate
    offset = torch.abs(y_coord - HALF)
    return scale * (HALF**power - offset**power)


def _solve() -> tuple[Tensor, Tensor, int]:
    """Fixed point of ``laplacian(nu(u), u) = -G``."""
    model = PowerLawTransportConfig(
        type=TransportModelType.POWER_LAW,
        k=_K,
        n=_EXPONENT,
        nuMin=1.0e-6,
        nuMax=100.0,
    )
    return solve_channel(
        model,
        initial=torch.zeros_like,
        iterations=_ITERS,
        relax=_RELAX,
        scheme=_SCHEME,
        solver=diagonal_pcg(1e-12, 400),
        label="power-law",
        tolerance=_TOLERANCE,
    )


if __name__ == "__main__":
    main()
