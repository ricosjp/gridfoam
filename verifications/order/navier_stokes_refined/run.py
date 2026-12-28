"""Observed order of the full SIMPLE solver on a refined mesh.

Kovasznay's exact steady Navier-Stokes solution at ``Re = 40`` (the
case of ``verifications/analytical/kovasznay``) is solved on three root
meshes, with and without a refined box ``[-0.125, 0.625] x [0.25, 1.0]``
that puts 2:1 faces across the region where the solution varies most.  Momentum,
pressure and the Rhie-Chow face flux all meet the hanging faces, so this
checks the coupled solver rather than one operator:

* ``uniform``: no refinement, ``Gauss linear orthogonal``;
* ``refined, orthogonal``: the same schemes on the refined mesh;
* ``refined, corrected``: ``Gauss linear corrected`` / ``corrected``
  with one non-orthogonal corrector.

The uniform and the corrected refined series must be second order.

Run from the repository root:

    uv run python -m verifications.order.navier_stokes_refined.run
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.ticker import NullFormatter
from verifications._common import save_figure
from verifications._kovasznay import (
    CASE,
    MESHES,
    exact_velocity,
    set_exact_walls,
)

from gridfoam.meta.config import GridfoamConfig
from gridfoam.runner import Runner, StepResult

_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "convergence.png"
_BOX = {"min": [-0.125, 0.25, 0.0], "max": [0.625, 1.0, 0.1], "level": 1}
# Smallest accepted order of the error next to 2:1 faces, by ``corrected``.
_LOCAL_ORDER = {False: 0.8, True: 1.7}
# Label, refined, corrected, smallest accepted order on the finest pair.
_SERIES = (
    ("uniform, orthogonal", False, False, 1.9),
    ("refined, orthogonal", True, False, 0.9),
    ("refined, corrected", True, True, 1.8),
)


def main() -> None:
    """Solve every series on every mesh and check the observed orders."""
    results: dict[str, list[tuple[float, float, int]]] = {}
    interface: dict[str, list[float]] = {}
    failed: list[str] = []
    for label, refined, corrected, minimum in _SERIES:
        results[label] = []
        interface[label] = []
        for nx, ny in MESHES:
            state = _run(nx, ny, refined=refined, corrected=corrected)
            error = _l2(state)
            cells = state.velocity.grid.num_cells
            results[label].append((1.5 / nx, error, cells))
            near = _interface_max(state) if refined else float("nan")
            interface[label].append(near)
            print(
                f"{label:>20}  {nx}x{ny}  cells {cells:>5}  "
                f"steps {state.index:>5}  L2 {error:.3e}  "
                f"max next to 2:1 faces {near:.3e}"
            )
        coarse, fine = results[label][-2][1], results[label][-1][1]
        order = math.log2(coarse / fine)
        print(f"{label:>20}  finest-pair order {order:.2f}")
        if order < minimum:
            failed.append(f"{label} order {order:.2f} < {minimum}")
        if refined:
            local = math.log2(interface[label][-2] / interface[label][-1])
            print(f"{label:>20}  order next to 2:1 faces {local:.2f}")
            if local < _LOCAL_ORDER[corrected]:
                failed.append(f"{label} order next to 2:1 faces {local:.2f}")
    _plot(results, interface)
    print(_PLOT)
    if failed:
        raise SystemExit(
            "refined Navier-Stokes check failed: " + "; ".join(failed)
        )


def _run(nx: int, ny: int, *, refined: bool, corrected: bool) -> StepResult:
    """Converge Kovasznay flow on ``nx`` x ``ny`` root cells."""
    data = copy.deepcopy(yaml.safe_load(CASE.read_text()))
    fluxel = data["fluxel"]
    fluxel["root_resolution"] = [nx, ny, 1]
    if refined:
        fluxel["target_level"] = 1
        fluxel["refinement_regions"] = [dict(_BOX)]
    simulator = data["simulator"]
    simulator["control"]["endTime"] = 20000
    mesh_tag = "refined" if refined else "uniform"
    tag = f"{mesh_tag}_{'corr' if corrected else 'orth'}"
    simulator["control"]["output"]["output_dir"] = str(
        _HERE / "outputs" / f"{tag}_{nx}x{ny}"
    )
    if corrected:
        simulator["fvSchemes"]["laplacianSchemes"] = {
            "default": "Gauss linear corrected"
        }
        simulator["fvSchemes"]["snGradSchemes"] = {"default": "corrected"}
    solution = simulator["fvSolution"]
    for name in ("p", "U"):
        solution["solvers"][name].update({"tolerance": 1e-12, "relTol": 0.01})
    solution["SIMPLE"].update(
        {
            "consistent": True,
            "nNonOrthogonalCorrectors": 1 if corrected else 0,
            "residualControl": {"p": 1e-9, "U": 1e-10},
        }
    )
    solution["relaxationFactors"] = {
        "fields": {"p": 1.0},
        "equations": {"U": 0.9},
    }
    state = Runner.from_config(GridfoamConfig.model_validate(data)).run(
        before_step=set_exact_walls
    )
    if not state.converged:
        raise RuntimeError(f"{tag} {nx}x{ny} did not converge")
    return state


def _interface_max(state: StepResult) -> float:
    """Largest velocity error in the cells that touch a 2:1 face."""
    grid = state.velocity.grid
    error = (state.velocity.data - exact_velocity(grid.cell_centers)).norm(
        dim=1
    )
    return float(error[grid.internal.hang_cell_mask].max())


def _l2(state: StepResult) -> float:
    """Volume-weighted RMS velocity error."""
    grid = state.velocity.grid
    error = state.velocity.data - exact_velocity(grid.cell_centers)
    volume = grid.cell_volumes
    return float(
        torch.sqrt(((error**2).sum(dim=1) * volume).sum() / volume.sum())
    )


def _plot(
    results: dict[str, list[tuple[float, float, int]]],
    interface: dict[str, list[float]],
) -> None:
    """RMS error and the error next to 2:1 faces against root cell size."""
    figure, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), sharex=True)
    colors = dict(zip(results, ("C0", "C1", "C2"), strict=True))
    spacing = np.array([row[0] for row in next(iter(results.values()))])
    panels = (
        (axes[0], {k: [r[1] for r in v] for k, v in results.items()}),
        (axes[1], {k: v for k, v in interface.items() if np.isfinite(v).all()}),
    )
    for axis, series in panels:
        for label, values in series.items():
            axis.loglog(
                spacing, values, marker="o", color=colors[label], label=label
            )
        top = max(values[0] for values in series.values())
        for order, style in ((1, "--"), (2, ":")):
            axis.loglog(
                spacing,
                top * 1.3 * (spacing / spacing[0]) ** order,
                color="gray",
                linestyle=style,
                linewidth=1.0,
                label=f"slope {order}",
            )
        axis.set_xlabel("root cell size h")
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(fontsize="small", loc="lower right")
    axes[0].set_ylabel("velocity error")
    axes[0].set_title("Whole domain (RMS)")
    axes[1].set_title("Cells next to 2:1 faces (maximum)")
    figure.suptitle("Kovasznay flow, Re = 40, with a refined box")
    figure.tight_layout()
    save_figure(figure, _PLOT)


if __name__ == "__main__":
    main()
