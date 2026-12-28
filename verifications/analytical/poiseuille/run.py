"""Plane Poiseuille profile from a constant pressure gradient.

``nu d^2 u/dy^2 = -G`` on ``y in [0, 1]`` with ``u = 0`` on both walls.
``nu = 1`` and ``G = 2`` give the parabola ``u = y (1 - y)``.

Run from the repository root:

    uv run python -m verifications.analytical.poiseuille.run
"""

from __future__ import annotations

from pathlib import Path

from verifications.analytical._channel import solve_channel
from verifications.analytical._profile import show_profile

_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "profile.png"


def main() -> None:
    """Solve the channel and write the parabola."""
    y_coord, velocity = solve_channel(lid_speed=0.0, gradient=2.0)
    exact = y_coord * (1.0 - y_coord)
    show_profile(_PLOT, y_coord, velocity, exact, quantity="u", limit=0.001)
    print(_PLOT)


if __name__ == "__main__":
    main()
