"""Turbulent backward-facing step of Driver and Seegmiller (1985).

Step height ``H = 1``, upstream channel ``8H`` and downstream ``9H``
(expansion ratio 1.125), ``Re_H = 36000``.  The inlet sits ``4H``
upstream of the step with 1/7-power boundary layers of thickness
``1.5H`` on both walls, as in the experiment, and a uniform core of
speed 1.  The case is solved with ``kOmegaSST`` and ``kEpsilon`` on
wall functions from rest: the cells inside the step form a closed
region, where an initial velocity has no outflow and drives the
pressure.  The reattachment point is where the streamwise velocity in
the floor cells turns positive behind the step; the experiment gives
``x_r/H = 6.26 +- 0.10``.  SST must land within 10 %; standard
k-epsilon is known to reattach early and only has to separate and
reattach.

Run from the repository root:

    uv run python validations/turbulence/backward_step/run.py
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
import yaml
from torch import Tensor

from gridfoam.boundary.conditions.basic import DirichletBC
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.meta.field_names import PHI, VELOCITY
from gridfoam.runner import Runner, Simulation
from gridfoam.runner.fields import initialise_flow

_STEP = 4.0
_HEIGHT = 1.0
_TOP = 9.0
_DELTA = 1.5
_SPACING = 1.0 / 6.0
_REFERENCE = 6.26
_REFERENCE_SPREAD = 0.10
# SST is the model of choice for this flow; standard k-epsilon is known
# to reattach early, so it only has to separate and reattach.
_SST_BAND = (0.9 * _REFERENCE, 1.1 * _REFERENCE)
_K_EPSILON_BAND = (0.6 * _REFERENCE, 1.15 * _REFERENCE)
_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "reattachment.png"


@dataclass(frozen=True)
class StepResult:
    """Floor velocity and reattachment of one closure.

    Attributes
    ----------
    label : str
        Closure name.
    x_coord : Tensor
        Distance behind the step over ``H`` of each floor cell.
    speed : Tensor
        Streamwise velocity of each floor cell.
    length : float or None
        Reattachment length ``x_r/H``, or ``None`` without one.
    steps : int
        SIMPLE iterations run.
    """

    label: str
    x_coord: Tensor
    speed: Tensor
    length: float | None
    steps: int


def main() -> None:
    """Run both closures, plot the floor velocity and check ``x_r``."""
    results = [
        _run("k-omega SST", _sst_case()),
        _run("k-epsilon", _k_epsilon_case()),
    ]
    failed = False
    for result, band in zip(results, (_SST_BAND, _K_EPSILON_BAND), strict=True):
        length = float("nan") if result.length is None else result.length
        print(f"{result.label}: steps {result.steps}, x_r/H = {length:.2f}")
        inside = result.length is not None and (
            band[0] <= result.length <= band[1]
        )
        failed = failed or not inside
    _plot(results)
    print(_PLOT)
    if failed:
        raise SystemExit("reattachment is outside the expected range")


def _sst_case() -> dict[str, Any]:
    """The case file as written: ``kOmegaSST``."""
    return yaml.safe_load(_CASE.read_text())


def _k_epsilon_case() -> dict[str, Any]:
    """The SST case with ``epsilon = Cmu k omega`` and ``kEpsilon``."""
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
    sim["properties"]["turbulence"]["model"] = "kEpsilon"
    # Every omega entry of the numerics becomes the epsilon entry.
    schemes = sim["fvSchemes"]["divSchemes"]
    _rename(schemes, "div(phi,omega)", "div(phi,epsilon)")
    solution = sim["fvSolution"]
    _rename(solution["solvers"], "(U|k|omega)", "(U|k|epsilon)")
    _rename(solution["SIMPLE"]["residualControl"], "omega", "epsilon")
    _rename(solution["relaxationFactors"]["equations"], "omega", "epsilon")
    output = sim["control"]["output"]
    output["output_dir"] = str(Path(output["output_dir"]) / "k_epsilon")
    return data


def _rename(entries: dict[str, object], old: str, new: str) -> None:
    entries[new] = entries.pop(old)


def _run(label: str, data: dict[str, object]) -> StepResult:
    config = GridfoamConfig.model_validate(data)
    state = Runner.from_config(config).run(before_step=_set_inlet)
    x_coord, speed = _floor(state.velocity.grid, state.velocity.data)
    return StepResult(
        label, x_coord, speed, _reattachment(x_coord, speed), state.index
    )


def _set_inlet(case: Simulation, index: int, time: float) -> None:
    """Set the boundary-layer inlet before the first solve."""
    if index != 1:
        return
    velocity = case.fields[VELOCITY]
    assert velocity.boundary is not None
    patches = dict(velocity.boundary.patches)
    patches[DomainBoundaryPatch.X_MINUS] = DirichletBC(_inlet(case.mesh.grid))
    case.fields[VELOCITY] = velocity.with_boundary_conditions(patches)
    case.fluxes[PHI] = initialise_flow(case.fields, case.pressure_name)


def _inlet(mesh: IGrid) -> Tensor:
    """1/7-power layers of thickness ``1.5H`` on the step top and the roof.

    Faces below the step top belong to the solid and get zero.
    """
    patch = mesh.patches[DomainBoundaryPatch.X_MINUS][0]
    y_coord = mesh.cell_centers[patch.adj_cells, 1] + patch.d_vec[:, 1]
    gap = torch.minimum(y_coord - _HEIGHT, _TOP - y_coord)
    ratio = torch.clamp(gap / _DELTA, min=0.0, max=1.0)
    speed = torch.pow(ratio, 1.0 / 7.0)
    value = torch.zeros((patch.num_faces, 3), dtype=mesh.dtype)
    value[:, 0] = torch.where(y_coord > _HEIGHT, speed, torch.zeros_like(speed))
    return value


def _floor(grid: IGrid, velocity: Tensor) -> tuple[Tensor, Tensor]:
    """Cells of the lowest row behind the step, ordered by ``x``."""
    centres = grid.cell_centers
    row = (centres[:, 1] < _SPACING) & (centres[:, 0] > _STEP)
    order = torch.argsort(centres[row, 0])
    x_coord = (centres[row, 0][order] - _STEP) / _HEIGHT
    return x_coord.cpu(), velocity[row, 0][order].cpu()


def _reattachment(x_coord: Tensor, speed: Tensor) -> float | None:
    """Last sign change from negative to positive ``u`` behind the step.

    A small corner eddy can turn ``u`` positive next to the step; the main
    bubble ends at the last change. The crossing is interpolated linearly.
    """
    found = None
    for index in range(1, x_coord.numel()):
        before, after = float(speed[index - 1]), float(speed[index])
        if before < 0.0 <= after:
            x0, x1 = float(x_coord[index - 1]), float(x_coord[index])
            found = x0 + (x1 - x0) * (-before) / (after - before)
    return found


def _plot(results: list[StepResult]) -> None:
    """Floor velocity of both closures and the measured reattachment."""
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.axhline(0.0, color="0.5", linewidth=0.8)
    axis.axvspan(
        _REFERENCE - _REFERENCE_SPREAD,
        _REFERENCE + _REFERENCE_SPREAD,
        color="0.85",
        label="Driver & Seegmiller x_r/H = 6.26",
    )
    for colour, result in zip(("C0", "C1"), results, strict=True):
        axis.plot(
            result.x_coord.numpy(),
            result.speed.numpy(),
            color=colour,
            label=result.label,
        )
        if result.length is not None:
            axis.axvline(result.length, color=colour, linestyle=":")
    axis.set_xlim(0.0, 15.0)
    axis.set_xlabel("x / H behind the step")
    axis.set_ylabel("u / U_ref in the floor cells")
    axis.set_title("Turbulent backward-facing step, Re_H = 36000")
    axis.legend(loc="best")
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
