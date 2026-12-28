"""Turbulent backward-facing step of Driver and Seegmiller (1985).

Step height ``H = 1``, upstream channel ``8H`` and downstream ``9H``
(expansion ratio 1.125), ``Re_H = 36000``.  The inlet sits ``4H``
upstream of the step with 1/7-power boundary layers of thickness
``1.5H`` on both walls, as in the experiment, and a uniform core of
speed 1.  A level-1 refinement box covers the step and recirculation
zone at ``h = H/12`` (median first-cell ``y+`` ~ 30-35 on the floor
behind the step).

The case is solved with ``kOmegaSST``, ``realizableKE`` and
``kEpsilon`` on wall functions from rest: the cells inside the step form
a closed region, where an initial velocity has no outflow and drives the
pressure.  The reattachment point is where the streamwise velocity in
the floor cells turns positive behind the step; the experiment gives
``x_r/H = 6.26 +- 0.10``, and the floor skin-friction measurements of
Driver and Seegmiller (NASA TMR ``cf.exp.dat``) are compared directly
over ``0 < x/H <= 14``.  SST must land within +-10 % on ``x_r/H`` and
match the experimental ``Cf`` profile within ``4.0e-4`` mean absolute
error; realizable k-epsilon must lengthen the bubble over standard
k-epsilon and stay within +-20 % of the experiment; standard k-epsilon
is known to reattach early and is checked against ``[0.6, 1.15]`` times
the experiment.

Run from the repository root:

    uv run python -m validations.turbulence.backward_step.run
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch import Tensor
from validations._common import floor_profile, reattachment
from verifications._common import save_figure, set_velocity_patches

from gridfoam.core.fields import require_boundary
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.meta.field_names import NU_EFF
from gridfoam.runner import Runner, Simulation, StepResult

_STEP = 4.0
_HEIGHT = 1.0
_TOP = 9.0
_DELTA = 1.5
_NU = 1.0 / 36000.0
_SPACING = 1.0 / 12.0
_REFERENCE = 6.26
_REFERENCE_SPREAD = 0.10
# Bottom-wall skin friction from Driver and Seegmiller (1985), as tabulated
# on the NASA Turbulence Modeling Resource (2DBFS, ``cf.exp.dat``):
# (x/H behind the step, Cf, experimental uncertainty).
_CF_EXPERIMENT = (
    (0.484, 0.09e-3, 0.014e-3),
    (1.804, -0.11e-3, 0.019e-3),
    (2.804, -0.52e-3, 0.109e-3),
    (3.804, -1.02e-3, 0.163e-3),
    (4.804, -0.82e-3, 0.123e-3),
    (5.882, -0.22e-3, 0.062e-3),
    (7.090, 0.45e-3, 0.167e-3),
    (7.978, 1.02e-3, 0.122e-3),
    (9.196, 1.18e-3, 0.106e-3),
    (11.196, 1.54e-3, 0.123e-3),
    (13.196, 1.73e-3, 0.121e-3),
)
# SST is the model of choice for this flow; realizable k-epsilon lengthens
# the bubble over standard k-epsilon via its strain-dependent Cmu (and
# overshoots by ~17 % with wall functions and the 1/7-power inlet here);
# standard k-epsilon is known to reattach early.
_SST_BAND = (0.9 * _REFERENCE, 1.1 * _REFERENCE)
_SST_CF_MAE = 4.0e-4
_REALIZABLE_BAND = (0.8 * _REFERENCE, 1.2 * _REFERENCE)
_K_EPSILON_BAND = (0.6 * _REFERENCE, 1.15 * _REFERENCE)
_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "reattachment.png"


@dataclass(frozen=True)
class ClosureResult:
    """Floor velocity, wall skin friction and reattachment of one closure.

    Attributes
    ----------
    label : str
        Closure name.
    x_coord : Tensor
        Distance behind the step over ``H`` of each floor cell.
    speed : Tensor
        Streamwise velocity of each floor cell.
    cf_x : Tensor
        Distance behind the step over ``H`` of each floor wall face.
    cf : Tensor
        Local skin-friction coefficient ``tau_w / (0.5 U_ref^2)`` on the
        floor wall faces.
    y_plus : float
        Median first-cell ``y+`` on the refined floor behind the step.
    cf_mae : float
        Mean absolute error against Driver and Seegmiller ``Cf`` over
        ``0 < x/H <= 14``.
    length : float or None
        Reattachment length ``x_r/H``, or ``None`` without one.
    steps : int
        SIMPLE iterations run.
    converged : bool
        Whether the run reached its residual control.
    """

    label: str
    x_coord: Tensor
    speed: Tensor
    cf_x: Tensor
    cf: Tensor
    y_plus: float
    cf_mae: float
    length: float | None
    steps: int
    converged: bool


def main() -> None:
    """Run all closures, plot floor velocity and Cf, and check ``x_r``."""
    cases = (
        ("k-omega SST", _sst_case(), _SST_BAND),
        (
            "realizable k-epsilon",
            _k_epsilon_case(model="realizableKE", slug="realizable_ke"),
            _REALIZABLE_BAND,
        ),
        ("k-epsilon", _k_epsilon_case(), _K_EPSILON_BAND),
    )
    results: list[ClosureResult] = []
    failed: list[str] = []
    for label, data, band in cases:
        result = _run(label, data)
        results.append(result)
        length = float("nan") if result.length is None else result.length
        cf_min = float(result.cf[result.cf_x <= 10.0].min())
        print(
            f"{result.label}: steps {result.steps}, "
            f"converged {result.converged}, x_r/H = {length:.2f}, "
            f"min Cf = {cf_min:.4e}, Cf MAE = {result.cf_mae:.4e}, "
            f"median y+ = {result.y_plus:.1f}"
        )
        if not result.converged:
            failed.append(f"{result.label} did not reach residual control")
        elif result.length is None or not (band[0] <= result.length <= band[1]):
            failed.append(
                f"{result.label} x_r/H = {length:.2f} outside "
                f"[{band[0]:.2f}, {band[1]:.2f}]"
            )
    sst, realizable, standard = results
    if sst.converged and sst.cf_mae > _SST_CF_MAE:
        failed.append(
            f"{sst.label} Cf MAE = {sst.cf_mae:.4e} > {_SST_CF_MAE:.4e}"
        )
    if (
        realizable.length is not None
        and standard.length is not None
        and realizable.length <= standard.length
    ):
        failed.append(
            "realizable k-epsilon did not lengthen reattachment over k-epsilon"
        )
    _plot(results)
    print(_PLOT)
    if failed:
        raise SystemExit("backward step check failed: " + "; ".join(failed))


def _sst_case() -> dict[str, Any]:
    """The case file as written: ``kOmegaSST``."""
    return yaml.safe_load(_CASE.read_text())


def _k_epsilon_case(
    *, model: str = "kEpsilon", slug: str = "k_epsilon"
) -> dict[str, Any]:
    """The SST case with ``epsilon = Cmu k omega`` and a k-epsilon closure."""
    data = copy.deepcopy(_sst_case())
    sim = data["simulator"]
    conditions = sim["conditions"]
    omega = conditions.pop("omega")
    epsilon = copy.deepcopy(omega)
    k = float(conditions["k"]["internal"])
    value = 0.09 * k * float(omega["internal"])
    epsilon["dimension"] = "[0 2 -3 0 0 0 0]"
    epsilon["internal"] = value
    for patch in epsilon["boundary"].values():
        if "value" in patch:
            patch["value"] = value
        if patch["type"] == "omegaWallFunction":
            patch["type"] = "epsilonWallFunction"
    conditions["epsilon"] = epsilon
    sim["properties"]["turbulence"]["model"] = model
    # Every omega entry of the numerics becomes the epsilon entry.
    schemes = sim["fvSchemes"]["divSchemes"]
    _rename(schemes, "div(phi,omega)", "div(phi,epsilon)")
    solution = sim["fvSolution"]
    _rename(solution["solvers"], "(U|k|omega)", "(U|k|epsilon)")
    _rename(solution["SIMPLE"]["residualControl"], "omega", "epsilon")
    _rename(solution["relaxationFactors"]["equations"], "omega", "epsilon")
    output = sim["control"]["output"]
    output["output_dir"] = str(Path(output["output_dir"]) / slug)
    return data


def _rename(entries: dict[str, object], old: str, new: str) -> None:
    entries[new] = entries.pop(old)


def _run(label: str, data: dict[str, object]) -> ClosureResult:
    config = GridfoamConfig.model_validate(data)
    state = Runner.from_config(config).run(before_step=_set_inlet)
    x_coord, speed = floor_profile(
        state.velocity.grid,
        state.velocity.data,
        step=_STEP,
        height=_HEIGHT,
        row=_SPACING,
    )
    cf_x, cf, y_plus = _floor_skin_friction(state)
    return ClosureResult(
        label=label,
        x_coord=x_coord,
        speed=speed,
        cf_x=cf_x,
        cf=cf,
        y_plus=y_plus,
        cf_mae=_cf_mae(cf_x, cf),
        length=reattachment(x_coord, speed),
        steps=state.index,
        converged=state.converged,
    )


def _cf_mae(cf_x: Tensor, cf: Tensor) -> float:
    """Mean absolute error against the Driver & Seegmiller ``Cf`` stations."""
    exp_x = np.array([row[0] for row in _CF_EXPERIMENT])
    exp_cf = np.array([row[1] for row in _CF_EXPERIMENT])
    predicted = np.interp(exp_x, cf_x.numpy(), cf.numpy())
    return float(np.abs(predicted - exp_cf).mean())


def _floor_skin_friction(state: StepResult) -> tuple[Tensor, Tensor, float]:
    """Local ``Cf`` along the floor behind the step and median ``y+``."""
    grid = state.velocity.grid
    side = grid.patches[DomainBoundaryPatch.Y_MINUS][0]
    x_face = side.face_centers(grid.cell_centers)[:, 0]
    keep = x_face > _STEP
    cells = side.adj_cells[keep]
    nu_eff = state.fields[NU_EFF]
    nu_face = require_boundary(nu_eff).psi.on_patch(side)[keep]
    dist = side.mag_d[keep]
    tau = nu_face * state.velocity.data[cells, 0] / dist
    order = torch.argsort(x_face[keep])
    x_rel = ((x_face[keep][order] - _STEP) / _HEIGHT).cpu()
    cf = (2.0 * tau[order]).cpu()
    refined = x_rel <= 14.0
    tau_refined = tau[order][refined].abs().cpu()
    y_plus_vals = dist[order][refined].cpu() * tau_refined.sqrt() / _NU
    return x_rel, cf, float(y_plus_vals.median())


def _set_inlet(case: Simulation, index: int, time: float) -> None:
    """Set the boundary-layer inlet before the first solve."""
    if index == 1:
        inlet = _inlet(case.mesh.grid)
        set_velocity_patches(case, {DomainBoundaryPatch.X_MINUS: inlet})


def _inlet(mesh: IGrid) -> Tensor:
    """1/7-power layers of thickness ``1.5H`` on the step top and the roof.

    Faces below the step top belong to the solid and get zero.
    """
    patch = mesh.patches[DomainBoundaryPatch.X_MINUS][0]
    y_coord = patch.face_centers(mesh.cell_centers)[:, 1]
    gap = torch.minimum(y_coord - _HEIGHT, _TOP - y_coord)
    ratio = torch.clamp(gap / _DELTA, min=0.0, max=1.0)
    speed = torch.pow(ratio, 1.0 / 7.0)
    value = torch.zeros((patch.num_faces, 3), dtype=mesh.dtype)
    value[:, 0] = torch.where(y_coord > _HEIGHT, speed, torch.zeros_like(speed))
    return value


def _plot(results: list[ClosureResult]) -> None:
    """Floor velocity and skin friction of all closures with reference."""
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), sharex=True)
    colors = ("C0", "C2", "C1")
    for axis in axes:
        axis.axhline(0.0, color="0.5", linewidth=0.8)
        axis.axvspan(
            _REFERENCE - _REFERENCE_SPREAD,
            _REFERENCE + _REFERENCE_SPREAD,
            color="0.85",
            label="Driver & Seegmiller x_r/H = 6.26",
        )
    for color, result in zip(colors, results, strict=True):
        axes[0].plot(
            result.x_coord.numpy(),
            result.speed.numpy(),
            color=color,
            label=result.label,
        )
        axes[1].plot(
            result.cf_x.numpy(),
            (result.cf * 1.0e3).numpy(),
            color=color,
            label=result.label,
        )
        if result.length is not None:
            axes[0].axvline(result.length, color=color, linestyle=":")
            axes[1].axvline(result.length, color=color, linestyle=":")
    exp_x = np.array([row[0] for row in _CF_EXPERIMENT])
    exp_cf = np.array([row[1] for row in _CF_EXPERIMENT]) * 1.0e3
    exp_err = np.array([row[2] for row in _CF_EXPERIMENT]) * 1.0e3
    axes[1].errorbar(
        exp_x,
        exp_cf,
        yerr=exp_err,
        fmt="ko",
        markersize=4,
        capsize=2.5,
        linewidth=1.0,
        zorder=5,
        label="Driver & Seegmiller Cf",
    )
    axes[0].set_xlim(0.0, 13.5)
    axes[0].set_xlabel("x / H behind the step")
    axes[0].set_ylabel("u / U_ref in the floor cells")
    axes[0].set_title("Floor velocity")
    axes[0].legend(loc="lower right", fontsize="small")
    axes[1].set_xlabel("x / H behind the step")
    axes[1].set_ylabel("Cf x 10^3")
    axes[1].set_title("Floor skin friction")
    axes[1].legend(loc="lower right", fontsize="small")
    figure.suptitle("Turbulent backward-facing step, Re_H = 36000")
    figure.tight_layout()
    save_figure(figure, _PLOT)


if __name__ == "__main__":
    main()
