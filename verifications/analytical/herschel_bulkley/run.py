"""Bingham plane Poiseuille flow.

Herschel-Bulkley with ``n = 1`` is a Bingham fluid,
``tau = tau0 + k |strain|`` once ``|tau|`` exceeds ``tau0``.  The channel
``y in [0, 1]`` then has a rigid plug around the centerline.  Yield-stress
channel flow is a standard commercial-solver and rheology check.

Run from the repository root:

    uv run python -m verifications.analytical.herschel_bulkley.run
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

from gridfoam.meta.config import HerschelBulkleyTransportConfig
from gridfoam.meta.enums import LaplacianScheme, TransportModelType

_K = 0.05
_TAU0 = 0.2
_NU0 = 1000.0
_ITERS = 1000
_RELAX = 0.3
_TOLERANCE = 1.0e-8
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "profile.png"
_SCHEME = LaplacianScheme.GAUSS_HARMONIC_ORTHOGONAL


def main() -> None:
    """Iterate the lagged viscosity and write the plug profile."""
    y_coord, velocity, steps = _solve()
    exact = _exact(y_coord)
    error = float((velocity - exact).abs().max())
    print(f"steps {steps}, max |u - Bingham| = {error:.3e}")
    if error > 5e-2:
        raise SystemExit("Bingham profile left the exact plug")
    plot_channel(y_coord, velocity, exact, "Bingham Poiseuille", _PLOT)
    print(_PLOT)


def _exact(y_coord: Tensor) -> Tensor:
    """Plug where ``G |y-1/2| <= tau0``, sheared flow outside it."""
    y_yield = HALF - _TAU0 / GRADIENT
    plug = (
        GRADIENT * (HALF * y_yield - 0.5 * y_yield**2) - _TAU0 * y_yield
    ) / _K
    local = torch.where(y_coord <= HALF, y_coord, 1.0 - y_coord)
    shear = (GRADIENT * (HALF * local - 0.5 * local**2) - _TAU0 * local) / _K
    inside = torch.abs(y_coord - HALF) <= (_TAU0 / GRADIENT)
    return torch.where(inside, plug, shear)


def _solve() -> tuple[Tensor, Tensor, int]:
    """Fixed point of ``laplacian(nu(u), u) = -G``."""
    model = HerschelBulkleyTransportConfig(
        type=TransportModelType.HERSCHEL_BULKLEY,
        k=_K,
        n=1.0,
        tau0=_TAU0,
        nu0=_NU0,
    )
    return solve_channel(
        model,
        initial=torch.zeros_like,
        iterations=_ITERS,
        relax=_RELAX,
        scheme=_SCHEME,
        solver=diagonal_pcg(1e-10, 800),
        label="Bingham",
        tolerance=_TOLERANCE,
    )


if __name__ == "__main__":
    main()
