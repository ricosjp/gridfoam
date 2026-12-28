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

from verifications._common import profile
from verifications.analytical._profile import show_profile

from gridfoam.meta.field_names import TEMPERATURE
from gridfoam.runner import Runner, StepResult

_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "profile.png"


def main() -> None:
    """Solve the slab and write the straight profile."""
    state = _run()
    y_coord, temperature = profile(state.fields[TEMPERATURE])
    if not float(state.velocity.data.norm(dim=1).max()) <= 1e-8:
        raise SystemExit("nonzero velocity in a conduction problem")
    print("Steps", state.index)
    show_profile(
        _PLOT, y_coord, temperature, y_coord, quantity="T", limit=1e-06
    )
    print(_PLOT)


def _run() -> StepResult:
    """Steady SIMPLE. Stop when the residual control is met."""
    last: StepResult | None = None
    for state in Runner.from_config(_CASE).iterate():
        last = state
    if last is None:
        raise RuntimeError("conduction took no step")
    return last


if __name__ == "__main__":
    main()
