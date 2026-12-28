"""HTC wall against the exact conduction profile of a Robin boundary.

Cold wall ``T = 0`` at ``y = 0``. The hot wall at ``y = 1`` uses
``externalWallHeatFluxTemperature`` in coefficient mode with
``h = 2000``, ``Ta = 1`` and ``rhoCpRef = 1000``, so the kinematic
coefficient is ``h_k = h / rhoCpRef = 2``. With the conductivity
``kappa = nu/Pr = 1`` the heat balance gives the straight profile
``T = Tw y`` with ``Tw = h_k / (h_k + kappa) = 2/3``. A wrong ``h``, a
wrong conductivity or ``rhoCpRef`` applied the wrong way changes ``Tw``.

Run from the repository root:

    uv run python -m verifications.analytical.wall_htc.run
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
_H_KINEMATIC = 2000.0 / 1000.0
_KAPPA = 1.0
_WALL = _H_KINEMATIC / (_H_KINEMATIC + _KAPPA)


def main() -> None:
    """Solve the HTC slab and compare with ``T = Tw y``."""
    state = _run()
    y_coord, temperature = profile(state.fields[TEMPERATURE])
    if not float(state.velocity.data.norm(dim=1).max()) <= 1e-8:
        raise SystemExit("nonzero velocity in a conduction problem")
    if not state.converged:
        raise SystemExit("wall_htc did not reach residual control")
    print("Steps", state.index)
    show_profile(
        _PLOT, y_coord, temperature, _WALL * y_coord, quantity="T", limit=1e-08
    )
    print(_PLOT)


def _run() -> StepResult:
    """Steady SIMPLE. Stop when the residual control is met."""
    last: StepResult | None = None
    for state in Runner.from_config(_CASE).iterate():
        last = state
    if last is None:
        raise RuntimeError("wall_htc took no step")
    return last


if __name__ == "__main__":
    main()
