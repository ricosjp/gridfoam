"""Autograd gradients of coupled and transient solves against differences.

``verifications/gradients/adjoint_gradient`` checks the fixed-point
adjoint of laminar SIMPLE.  This case checks the two other differentiable
paths, where autograd records every executed update:

* **Heat and buoyancy.**  The differentially heated cavity of
  ``validations/heat/heated_cavity`` (``Ra = 1000``) on 12 x 12 cells,
  40 SIMPLE iterations with the energy equation and the Boussinesq body
  force (``examples/_differentiable.py``).  The objective is the mean
  vertical velocity next to the hot wall; it depends on the hot-wall
  temperature and the Prandtl number only through the coupled heat and
  momentum equations.  Convection uses ``Gauss linear`` instead of the
  case's ``Gauss upwind``: upwind picks the upstream cell by the sign of
  each face flux, so the objective has kinks where a flux changes sign,
  and a central difference across a kink errs in proportion to ``h``
  rather than ``h^2``.  With upwind, ``d/d T_hot`` fell with slope 0.75
  between the two largest steps.
* **Transient flow.**  A lid-driven cavity at ``Re = 100`` on 12 x 12
  cells, 20 PISO steps of ``dt = 0.01`` (``FlowProblem``).  The initial
  velocity is the case's start plus ``eps`` times a smooth field, and the
  objective is the mean ``u`` in the upper half after the last step.

Each derivative is compared with the central difference
``(J(p + h) - J(p - h)) / 2h`` for ``h = 1e-2 ... 1e-5``.  Autograd
differentiates each linear solve as if it were exact (implicit
derivative), so it returns the derivative of the exactly solved updates,
whereas the central difference sees the executed, truncated solves.  The
mismatch must fall as ``h^2`` (slope 2), provided the objective is smooth
around the point, until it reaches the difference between those two
functions.  That floor does not depend on ``h`` and scales with the
linear-solver tolerance: for ``d/d T_hot`` it was ``5e-7`` at ``1e-9``,
``4e-9`` at ``1e-13`` and ``1e-10`` at ``1e-14``.  The heated solves are
therefore converged to ``1e-14``.

Turbulence models have no differentiable path: ``FlowProblem`` and the
adjoint accept laminar flow only.

Run from the repository root:

    uv run python -m verifications.gradients.gradients.run
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from examples._differentiable import probe, solve
from torch import Tensor
from verifications._common import save_figure

from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import TEMPERATURE
from gridfoam.post.regions import BoxRegion, region_mean
from gridfoam.runner.flow_problem import prepare_flow_problem

_ROOT = Path(__file__).resolve().parents[3]
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "taylor.png"
_HEATED = _ROOT / "validations" / "heat" / "heated_cavity" / "case.yaml"
_CAVITY = _ROOT / "validations" / "flow" / "ghia_cavity" / "case.yaml"
_STEPS = (1e-2, 1e-3, 1e-4, 1e-5)
_CELLS = 12
_SIMPLE_ITERATIONS = 40
_PISO_STEPS = 20
_FLOOR = 1e-6
_MIN_SLOPE = 1.8


def main() -> None:
    """Compare every derivative with central differences."""
    heated = _heated_case()
    hot_probe = probe("U", (0.0, 0.25, 0.0), (0.25, 0.75, 0.1))

    def heat_objective(hot: Tensor, prandtl: Tensor) -> Tensor:
        value = solve(
            heated,
            hot_probe,
            iterations=_SIMPLE_ITERATIONS,
            dirichlet={TEMPERATURE: {"domain:xMinus": hot}},
            pr=prandtl,
        )
        return value[1]

    problem = prepare_flow_problem(_transient_case())
    grid = problem.grid
    centers = grid.cell_centers
    bump = torch.zeros(grid.num_cells, 3, dtype=grid.dtype)
    bump[:, 0] = torch.sin(math.pi * centers[:, 0]) * torch.sin(
        math.pi * centers[:, 1]
    )
    start = torch.zeros(grid.num_cells, 3, dtype=grid.dtype)  # case start
    upper = BoxRegion((0.0, 0.5, 0.0), (1.0, 1.0, 0.1)).select(grid)

    def transient_objective(eps: Tensor) -> Tensor:
        result = problem.solve(start + eps * bump, steps=_PISO_STEPS)
        return region_mean(result.velocity, upper, component=0)

    cases: dict[str, tuple[Callable[..., Tensor], tuple[float, ...], int]] = {
        "heat: d/d T_hot": (heat_objective, (1.0, 0.71), 0),
        "heat: d/d Pr": (heat_objective, (1.0, 0.71), 1),
        "transient: d/d eps": (transient_objective, (0.0,), 0),
    }
    mismatch: dict[str, list[float]] = {}
    failed: list[str] = []
    for label, (objective, point, index) in cases.items():
        exact = _autograd(objective, point, index)
        mismatch[label] = []
        for step in _STEPS:
            central = _central(objective, point, index, step)
            relative = abs(central - exact) / abs(central)
            mismatch[label].append(relative)
            print(
                f"{label:<20} h = {step:.0e}  autograd {exact:+.10e}  "
                f"central {central:+.10e}  relative {relative:.2e}"
            )
        slope = math.log10(mismatch[label][0] / mismatch[label][1])
        print(f"{label:<20} slope {slope:.2f}, best {min(mismatch[label]):.1e}")
        if slope < _MIN_SLOPE or min(mismatch[label]) > _FLOOR:
            failed.append(label)
    _plot(mismatch)
    print(_PLOT)
    if failed:
        raise SystemExit("gradient check failed: " + ", ".join(failed))


def _heated_case() -> Path:
    """The heated cavity on ``_CELLS`` cells, written next to the outputs."""
    data = copy.deepcopy(yaml.safe_load(_HEATED.read_text()))
    data["fluxel"]["root_resolution"] = [_CELLS, _CELLS, 1]
    data["simulator"]["control"]["output"]["output_dir"] = str(
        _HERE / "outputs" / "heated"
    )
    # Upwind convection switches its upstream cell with the sign of each
    # face flux, which puts kinks into the objective; central differences
    # across a kink converge only as ``h``.  Linear interpolation is
    # smooth, and stable at this Peclet number.
    divergence = data["simulator"]["fvSchemes"]["divSchemes"]
    for term in ("div(phi,T)", "div(phi,U)"):
        divergence[term] = "Gauss linear"
    # Autograd differentiates each linear solve as if it were exact, so
    # the solves must be: a loose tolerance makes the executed function
    # jump with the number of Krylov iterations, and even a tight one
    # leaves an h-independent floor proportional to it (``4e-9`` for
    # ``d/d T_hot`` at ``1e-13``).
    for solver in data["simulator"]["fvSolution"]["solvers"].values():
        solver.update({"tolerance": 1e-14, "relTol": 0.0, "maxIter": 5000})
    path = _HERE / "outputs" / "heated_case.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data))
    return path


def _transient_case() -> GridfoamConfig:
    """Lid-driven cavity at ``Re = 100`` with PISO."""
    data = copy.deepcopy(yaml.safe_load(_CAVITY.read_text()))
    data["fluxel"]["root_resolution"] = [_CELLS, _CELLS, 1]
    simulator = data["simulator"]
    simulator["control"].update({"deltaT": 0.01, "endTime": 1.0})
    simulator["control"]["output"]["output_dir"] = str(
        _HERE / "outputs" / "transient"
    )
    simulator["fvSchemes"]["ddtSchemes"] = {"default": "Euler"}
    solution = simulator["fvSolution"]
    for name in ("p", "U"):
        solution["solvers"][name].update({"tolerance": 1e-12, "relTol": 0.0})
        solution["solvers"][f"{name}Final"] = dict(solution["solvers"][name])
    simple = solution.pop("SIMPLE")
    solution["PISO"] = {
        "nCorrectors": 2,
        "nNonOrthogonalCorrectors": 0,
        "pRefCell": simple["pRefCell"],
        "pRefValue": simple["pRefValue"],
    }
    solution.pop("relaxationFactors", None)
    return GridfoamConfig.model_validate(data)


def _tensor(value: float, *, grad: bool = False) -> Tensor:
    return torch.tensor(value, dtype=torch.float64, requires_grad=grad)


def _autograd(
    objective: Callable[..., Tensor], point: tuple[float, ...], index: int
) -> float:
    """Derivative of ``objective`` in argument ``index`` by autograd."""
    arguments = [_tensor(value, grad=True) for value in point]
    objective(*arguments).backward()
    gradient = arguments[index].grad
    assert gradient is not None
    return float(gradient)


def _central(
    objective: Callable[..., Tensor],
    point: tuple[float, ...],
    index: int,
    step: float,
) -> float:
    """Central difference in argument ``index``."""
    values = []
    for sign in (1.0, -1.0):
        shifted = list(point)
        shifted[index] += sign * step
        with torch.no_grad():
            values.append(float(objective(*[_tensor(v) for v in shifted])))
    return (values[0] - values[1]) / (2.0 * step)


def _plot(mismatch: dict[str, list[float]]) -> None:
    """Relative mismatch against the step, with a slope-2 guide."""
    steps = np.array(_STEPS)
    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    for label, values in mismatch.items():
        axis.loglog(steps, values, marker="o", label=label)
    top = max(values[0] for values in mismatch.values())
    axis.loglog(
        steps,
        top * 1.6 * (steps / steps[0]) ** 2,
        color="gray",
        linestyle=":",
        label="slope 2",
    )
    axis.set_xlabel("finite-difference step h")
    axis.set_ylabel("|central - autograd| / |central|")
    axis.set_title("Autograd through coupled and transient solves")
    axis.legend(fontsize="small")
    axis.grid(True, which="both", alpha=0.3)
    figure.tight_layout()
    save_figure(figure, _PLOT)


if __name__ == "__main__":
    main()
