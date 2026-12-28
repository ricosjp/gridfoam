"""Plane Couette flow between a fixed wall and a moving wall.

``d^2 u/dy^2 = 0`` on ``y in [0, 1]``, with ``u(0) = 0`` and ``u(1) = 1``.
The velocity is the straight line ``u = y``.  Fluent and STAR-CCM+ use
this as the laminar Couette verification.

Run from the repository root:

    uv run python -m verifications.analytical.couette.run
"""

from __future__ import annotations

from pathlib import Path

from verifications.analytical._channel import solve_channel
from verifications.analytical._profile import show_profile

_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "profile.png"


def main() -> None:
    """Solve the channel and write the straight profile."""
    y_coord, velocity = solve_channel(lid_speed=1.0, gradient=0.0)
    show_profile(_PLOT, y_coord, velocity, y_coord, quantity="u", limit=1e-08)
    print(_PLOT)


if __name__ == "__main__":
    main()
