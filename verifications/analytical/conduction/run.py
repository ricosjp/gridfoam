"""Steady conduction between two isothermal walls.

``d^2 T/dy^2 = 0`` on ``y in [0, 1]``, with ``T(0) = 0`` and ``T(1) = 1``.
The temperature is the straight line ``T = y``.  Expansion is zero, so
the energy equation of buoyantBoussinesq reduces to Laplace's equation.
Fluent and STAR-CCM+ use this planar-wall check for the energy equation,
and OpenFOAM's ``laplacianFoam`` solves the same problem.

Run from the repository root:

    uv run python -m verifications.analytical.conduction.run
"""

from __future__ import annotations

from pathlib import Path

from verifications.analytical._profile import conduction_profile, show_profile

_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "profile.png"


def main() -> None:
    """Solve the slab and write the straight profile."""
    y_coord, temperature = conduction_profile(_CASE)
    show_profile(
        _PLOT, y_coord, temperature, y_coord, quantity="T", limit=1e-06
    )
    print(_PLOT)


if __name__ == "__main__":
    main()
