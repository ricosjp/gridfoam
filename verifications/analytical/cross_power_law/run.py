"""Cross-power-law plane Poiseuille flow.

The viscosity is OpenFOAM's ``nonNewtonianIcoFoam/offsetCylinder`` model,

``nu = (nu0 - nuInf) / (1 + (m |strain|)^n) + nuInf``

with that tutorial's coefficients.  Stress in a channel is linear, so the
exact speed follows by integrating the inverted constitutive law.  The
cylinder tutorial itself has no analytical profile.

Run from the repository root:

    uv run python -m verifications.analytical.cross_power_law.run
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

from gridfoam.meta.config import CrossPowerLawTransportConfig
from gridfoam.meta.enums import LaplacianScheme, TransportModelType

_NU0 = 0.01
_NU_INF = 10.0
_M = 0.4
_EXPONENT = 3.0
_ITERS = 500
_RELAX = 0.4
_TOLERANCE = 1.0e-8
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "profile.png"
_SCHEME = LaplacianScheme.GAUSS_HARMONIC_ORTHOGONAL


def main() -> None:
    """Iterate the lagged viscosity and write the profile."""
    y_coord, velocity, steps = _solve()
    exact = _exact(y_coord)
    error = float((velocity - exact).abs().max())
    print(f"steps {steps}, max |u - Cross| = {error:.3e}")
    plot_channel(y_coord, velocity, exact, "Cross-power-law Poiseuille", _PLOT)
    print(_PLOT)
    # Observed 4e-3; constant nu or a sqrt(2) strain-rate error exceeds 0.08.
    if error > 1e-2:
        raise SystemExit("Cross profile left the integrated channel")


def _exact(y_coord: Tensor) -> Tensor:
    """Integrate ``du/dy = sign * rate(|G (1/2 - y)|)`` from the wall."""
    y_line = torch.linspace(0.0, 1.0, 801, dtype=y_coord.dtype)
    stress = GRADIENT * torch.abs(HALF - y_line)
    rate = _rate(stress)
    sign = torch.where(y_line < HALF, 1.0, -1.0)
    gradient = sign * rate
    step = y_line[1] - y_line[0]
    increment = 0.5 * (gradient[:-1] + gradient[1:]) * step
    speed = torch.zeros_like(y_line)
    speed[1:] = torch.cumsum(increment, dim=0)
    return _sample(y_line, speed, y_coord)


def _rate(stress: Tensor) -> Tensor:
    """Invert ``nu(rate) * rate = stress`` by bisection.

    Newton overshoots because ``nu`` jumps by orders of magnitude.
    """
    upper = torch.clamp(stress / min(_NU0, _NU_INF), min=0.0)
    lower = torch.zeros_like(stress)
    rate = upper
    for _ in range(50):
        rate = 0.5 * (lower + upper)
        group = 1.0 + torch.pow(_M * rate, _EXPONENT)
        nu = (_NU0 - _NU_INF) / group + _NU_INF
        too_high = nu * rate > stress
        upper = torch.where(too_high, rate, upper)
        lower = torch.where(too_high, lower, rate)
    return rate


def _sample(y_line: Tensor, speed: Tensor, y_coord: Tensor) -> Tensor:
    """Linear sample of a wall-to-wall profile."""
    index = torch.searchsorted(y_line, y_coord).clamp(1, y_line.numel() - 1)
    left = index - 1
    span = y_line[index] - y_line[left]
    weight = (y_coord - y_line[left]) / span
    return speed[left] + weight * (speed[index] - speed[left])


def _solve() -> tuple[Tensor, Tensor, int]:
    """Fixed point of ``laplacian(nu(u), u) = -G``."""
    model = CrossPowerLawTransportConfig(
        type=TransportModelType.CROSS_POWER_LAW,
        nu0=_NU0,
        nuInf=_NU_INF,
        m=_M,
        n=_EXPONENT,
    )
    return solve_channel(
        model,
        initial=torch.zeros_like,
        iterations=_ITERS,
        relax=_RELAX,
        scheme=_SCHEME,
        solver=diagonal_pcg(1e-12, 400),
        label="Cross",
        tolerance=_TOLERANCE,
    )


if __name__ == "__main__":
    main()
