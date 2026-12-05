"""Vortex shedding behind a circular cylinder at ``Re = 100``.

The geometry, boundary conditions and immersed cylinder of
``validations/flow/cylinder`` with ``nu = 0.01``, solved with PIMPLE and
``backward`` time stepping (``dt = 0.05``) on the ``D/16`` mesh.  A small
antisymmetric disturbance in the wake starts the shedding early.  Over
the last 40 time units of 80 (about seven periods; the lift amplitude
settles near ``t = 50``) the script measures

* the Strouhal number ``St = f D / U`` from the zero crossings of the
  lift coefficient;
* the mean drag coefficient and the lift amplitude.

References for an unconfined cylinder: Williamson (1996), Annu. Rev.
Fluid Mech. 28, 477, https://doi.org/10.1146/annurev.fl.28.010196.002401,
``St = 0.164`` from experiments; computations give a mean ``Cd`` of about
1.33-1.35 and a lift amplitude of about 0.33 (e.g. Park, Kwon & Choi
1998, KSME Int. J. 12, 1200, https://doi.org/10.1007/BF02942594).  The
side walls block 3.3 % of the slab, which raises all three slightly.

Run from the repository root:

    uv run python validations/flow/cylinder_shedding/run.py
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import PHI, VELOCITY
from gridfoam.runner import Runner, Simulation
from gridfoam.runner.fields import initialise_flow

_HERE = Path(__file__).resolve().parent
_CASE = _HERE.parent / "cylinder" / "case.yaml"
_PLOT = _HERE / "plots" / "lift.png"
_HISTORY = _HERE / "outputs" / "history.npz"
_LEVEL = 4
_DT = 0.05
_END = 80.0
_WINDOW = 40.0  # last stretch of time analysed, about seven periods
_STROUHAL = (0.155, 0.180)
# The D/16 wall spacing under-predicts the drag by about 8 %, as in the
# steady runs of validations/flow/cylinder; the bands allow for that.
_MEAN_DRAG = (1.15, 1.45)
_LIFT_AMPLITUDE = (0.25, 0.42)


def main() -> None:
    """Run the shedding cylinder and check St, mean Cd and lift."""
    times, drag, lift = _run()
    _HISTORY.parent.mkdir(parents=True, exist_ok=True)
    np.savez(_HISTORY, time=times, drag=drag, lift=lift)
    window = times >= times[-1] - _WINDOW
    period, crossings = _period(times[window], lift[window])
    strouhal = 1.0 / period
    mean_drag = float(drag[window].mean())
    amplitude = 0.5 * float(lift[window].max() - lift[window].min())
    print(
        f"St {strouhal:.4f} ({crossings} upward crossings), mean Cd "
        f"{mean_drag:.4f}, lift amplitude {amplitude:.4f}"
    )
    _plot(times, drag, lift, strouhal)
    print(_PLOT)
    failed = []
    for name, value, band in (
        ("St", strouhal, _STROUHAL),
        ("mean Cd", mean_drag, _MEAN_DRAG),
        ("lift amplitude", amplitude, _LIFT_AMPLITUDE),
    ):
        if not band[0] <= value <= band[1]:
            failed.append(f"{name} {value:.3f} outside {band}")
    if crossings < 5:
        failed.append("fewer than five periods in the window")
    if failed:
        raise SystemExit("shedding check failed: " + "; ".join(failed))


def _run() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """March to ``_END`` and return the force-coefficient history."""
    data = copy.deepcopy(yaml.safe_load(_CASE.read_text()))
    fluxel = data["fluxel"]
    fluxel["target_level"] = _LEVEL
    near, far = fluxel["refinement_regions"]
    near["level"] = _LEVEL - 1
    far["level"] = _LEVEL - 2
    simulator = data["simulator"]
    simulator["properties"]["transport"]["nu"] = 0.01
    simulator["control"].update({"deltaT": _DT, "endTime": _END})
    simulator["control"]["output"]["output_dir"] = str(_HERE / "outputs")
    simulator["fvSchemes"]["ddtSchemes"] = {"default": "backward"}
    solution = simulator["fvSolution"]
    solution["solvers"]["p"].update({"tolerance": 1e-7, "relTol": 0.01})
    solution["solvers"]["U"].update({"tolerance": 1e-8, "relTol": 0.1})
    solution["solvers"]["pFinal"] = {**solution["solvers"]["p"], "relTol": 0.0}
    solution["solvers"]["UFinal"] = {**solution["solvers"]["U"], "relTol": 0.0}
    simple = solution.pop("SIMPLE")
    solution["PIMPLE"] = {
        "nOuterCorrectors": 2,
        "nCorrectors": 2,
        "nNonOrthogonalCorrectors": 1,
        "consistent": False,
        "pRefCell": simple["pRefCell"],
        "pRefValue": simple["pRefValue"],
    }
    solution["relaxationFactors"] = {
        "fields": {"p": 1.0},
        "equations": {"U": 1.0},
    }
    simulator["post_processing"]["forceCoeff"]["writeInterval"] = 1
    config = GridfoamConfig.model_validate(data)
    times, drag, lift = [], [], []
    for state in Runner(config).iterate(before_step=_disturb):
        if state.forces is None:
            continue
        times.append(state.time)
        drag.append(float(state.forces.coefficients.Cd))
        lift.append(float(state.forces.coefficients.Cl))
    return np.array(times), np.array(drag), np.array(lift)


def _disturb(case: Simulation, index: int, time: float) -> None:
    """Add an antisymmetric cross-flow bump in the near wake at the start."""
    if index != 1:
        return
    velocity = case.fields[VELOCITY]
    centers = case.mesh.grid.cell_centers
    x_coord, y_coord = centers[:, 0], centers[:, 1]
    bump = torch.exp(-((x_coord - 2.0) ** 2 + y_coord**2))
    data = velocity.data.clone()
    data[:, 1] = data[:, 1] + 0.2 * bump
    case.fields[VELOCITY] = velocity.with_data(data)
    case.fluxes[PHI] = initialise_flow(case.fields, case.pressure_name)


def _period(times: np.ndarray, lift: np.ndarray) -> tuple[float, int]:
    """Mean period from linearly interpolated upward zero crossings."""
    centred = lift - lift.mean()
    up = np.nonzero((centred[:-1] < 0.0) & (centred[1:] >= 0.0))[0]
    crossings = times[up] - centred[up] * (times[up + 1] - times[up]) / (
        centred[up + 1] - centred[up]
    )
    if crossings.size < 2:
        return math.inf, int(crossings.size)
    return float(np.diff(crossings).mean()), int(crossings.size)


def _plot(
    times: np.ndarray, drag: np.ndarray, lift: np.ndarray, strouhal: float
) -> None:
    """Drag and lift histories with the analysed window shaded."""
    figure, axis = plt.subplots(figsize=(10.0, 4.0))
    axis.plot(times, drag, label="Cd")
    axis.plot(times, lift, label="Cl")
    axis.axvspan(times[-1] - _WINDOW, times[-1], color="grey", alpha=0.15)
    # The first steps carry a start-up transient far outside the range.
    settled = times > 5.0
    low = min(float(lift[settled].min()), float(drag[settled].min()))
    high = max(float(lift[settled].max()), float(drag[settled].max()))
    axis.set_ylim(low - 0.2, high + 0.2)
    axis.set_xlabel("time t U / D")
    axis.set_ylabel("coefficient")
    axis.set_title(
        f"Re = 100, wall spacing D/{2**_LEVEL}: St = {strouhal:.3f} "
        "(analysed window shaded)"
    )
    axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
