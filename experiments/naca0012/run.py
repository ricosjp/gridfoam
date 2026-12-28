"""NACA 0012 at Re = 6e6: steady kOmegaSST against experiment and CFL3D.

The 2DN00 validation case of the NASA Turbulence Modeling Resource: the
NACA 0012 closed with a sharp trailing edge, chord c = 1, Re = 6e6, fully
turbulent. For each angle of attack the airfoil STL is rotated about the
quarter chord (nose up), immersed in a one-cell-thick slab of
``case.yaml`` and converged with SIMPLE and wall functions.

Each run writes ``outputs/alpha_<a>/``:

``summary.json``
    Final ``Cl``, ``Cd``, number of steps and convergence.
``surface.csv``
    One row per immersed wall face: ``x/c``, side and ``Cp``.
``strips.csv``
    ``Cf`` and the first-cell ``y+`` averaged on strips of the chord.

``plot.py`` compares them with Ladson (1988), Gregory & O'Reilly (1970)
and the CFL3D SST solution on the 897x257 grid.

Run from the repository root::

    uv run python experiments/naca0012/run.py               # alpha 0 and 10
    uv run python experiments/naca0012/run.py --alpha 10

Status (alpha = 10, 600 SIMPLE steps, not converged, about 28 min and
14.6 GB of host memory for the mesh build): Cl 0.951 and Cd 0.0375
against CFL3D SST 1.078 and 0.0124. Cp follows CFL3D and the experiments
except for a suction peak of -4.4 against -5.6 and a short bubble over
x/c 0.02-0.07; Cf stays below CFL3D on both surfaces. What was found on
the way, in the order it was tried:

* SIMPLEC (``consistent``) diverges within 40 steps; plain SIMPLE with
  relaxation 0.7 diverges once the inflow turbulence is raised. The
  relaxation of ``case.yaml`` (p 0.2, the rest 0.5) is stable.
* With the surface cells at c/819 the suction peak reaches only -2.9 and
  the layer separates over x/c 0.02-0.2: the leading-edge box fixes most
  of that (Cd 0.052 to 0.038).
* Inflow turbulence (TMR's 0.052 % against 5 % with nut/nu 100) changes
  the leading-edge wall cells from laminar to turbulent but leaves Cl
  and Cd unchanged. The wall functions keep a wall cell laminar while
  its k-based y+ is below yPlusLam, as in OpenFOAM and as seen on
  ``validations/turbulence/flat_plate``; no defect was found in them.
* Two or three cells across the boundary layer leave it thin and weakly
  turbulent (nut/nu ~ 100) and the upper layer near separation. The
  surface band brings the upper layer back (Cf > 0 to the trailing edge)
  and raises Cl from 0.91 to 0.95.

The remaining gap is resolution that the mesh build cannot afford here:
fluxel refines the slab in 3-D before merging it back into one layer, so
a level-L cell costs 2^L cells while building. Refinement that leaves the
slab axis alone would lift that limit.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml
from matplotlib.path import Path as MplPath
from torch import Tensor

from gridfoam.core.fields import require_boundary
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.fv.operators.grad import grad
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.enums import GradScheme
from gridfoam.meta.field_names import NU_EFF
from gridfoam.post.forces.integration import integrate_forces
from gridfoam.runner import Runner, StepResult

ROOT = Path("experiments/naca0012")
CASE = ROOT / "case.yaml"
OUTPUTS = ROOT / "outputs"
PATCH = "airfoil"
ALPHAS = (0.0, 10.0)
SPEED = 1.0
NU = SPEED / 6.0e6  # Re = 6e6 on the chord; must match case.yaml
# Spanwise extent of the STL: longer than the slab.
SPAN = (-1.0, 3.5)
N_POINTS = 400  # points per surface, cosine-clustered at both ends
N_STRIPS = 40  # Cf strips per surface
BAND = 0.01  # thickness of the level-6 band along the surface
BAND_SEGMENTS = 40  # boxes per surface that make up the band


def alpha_dir(alpha: float) -> Path:
    return OUTPUTS / f"alpha_{alpha:g}"


def airfoil_points(n: int = N_POINTS) -> np.ndarray:
    """Closed contour, counter-clockwise from the trailing edge.

    The TMR definition: the NACA 0012 scaled so that it closes with a
    sharp trailing edge at x = 1.
    """
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n)))
    y = 0.594689181 * (
        0.298222773 * np.sqrt(x)
        - 0.127125232 * x
        - 0.357907906 * x**2
        + 0.291984971 * x**3
        - 0.105174606 * x**4
    )
    y[-1] = 0.0
    upper = np.stack([x[::-1], y[::-1]], axis=1)  # TE -> LE
    lower = np.stack([x[1:-1], -y[1:-1]], axis=1)  # LE -> TE, no repeats
    return np.concatenate([upper, lower])


def to_world(points: np.ndarray, alpha: float) -> np.ndarray:
    """Rotate airfoil-frame points nose-up by ``alpha`` about x = c/4."""
    a = math.radians(alpha)
    rotation = np.array(
        [[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]
    )
    pivot = np.array([0.25, 0.0])
    return (points - pivot) @ rotation.T + pivot


def to_airfoil(points: np.ndarray, alpha: float) -> np.ndarray:
    """Inverse of ``to_world``."""
    return to_world(points, -alpha)


def write_stl(path: Path, alpha: float) -> np.ndarray:
    """Extrude the rotated contour along z, with closed ends."""
    contour = to_world(airfoil_points(), alpha)
    z0, z1 = SPAN
    triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    count = len(contour)
    for i in range(count):
        a, b = contour[i], contour[(i + 1) % count]
        a0, b0 = np.append(a, z0), np.append(b, z0)
        a1, b1 = np.append(a, z1), np.append(b, z1)
        triangles += [(a0, b0, b1), (a0, b1, a1)]
    # The airfoil is convex: fan both ends from an interior point.
    center = to_world(np.array([[0.3, 0.0]]), alpha)[0]
    for i in range(count):
        a, b = contour[i], contour[(i + 1) % count]
        triangles.append(
            (np.append(center, z0), np.append(b, z0), np.append(a, z0))
        )
        triangles.append(
            (np.append(center, z1), np.append(a, z1), np.append(b, z1))
        )
    lines = [f"solid {PATCH}"]
    for p, q, r in triangles:
        normal = np.cross(q - p, r - p)
        normal /= np.linalg.norm(normal)
        lines += [
            f"  facet normal {normal[0]:.9e} {normal[1]:.9e} {normal[2]:.9e}",
            "    outer loop",
            *(
                f"      vertex {v[0]:.12e} {v[1]:.12e} {v[2]:.12e}"
                for v in (p, q, r)
            ),
            "    endloop",
            "  endfacet",
        ]
    lines.append(f"endsolid {PATCH}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return contour


def config(alpha: float, end_time: int | None = None) -> GridfoamConfig:
    """``case.yaml`` with the STL, the output and the airfoil boxes."""
    data = copy.deepcopy(yaml.safe_load(CASE.read_text()))
    out = alpha_dir(alpha)
    contour = write_stl(out / "airfoil.stl", alpha)
    (x0, y0), (x1, y1) = contour.min(0), contour.max(0)
    fluxel = data["fluxel"]
    fluxel["mesh_path"] = str(out / "airfoil.stl")
    z = [fluxel["domain"]["lower"][2], fluxel["domain"]["upper"][2]]
    # Leading edge (level 7, c/1638): resolves the suction peak, which
    # otherwise separates as a bubble over x/c 0.02-0.2. The surface band
    # (level 6, c/819) puts about ten cells across the boundary layer;
    # with the surface cells alone it was two or three cells thick and
    # the upper layer ran near separation. Box ends meet the ~15 GB that
    # the 3-D build takes: a 0.012c band with this box runs out of memory.
    (lx, ly) = to_world(np.array([[0.0, 0.0]]), alpha)[0]
    boxes = [
        ("leading_edge", (lx - 0.01, ly - 0.015), (lx + 0.035, ly + 0.025), 7),
        *_surface_band(alpha),
        # Boundary layer (level 5, c/410), near wake (4) and the region
        # the airfoil turns the stream in (3). The upper side and the wake
        # get the larger margins: the suction-side layer is the thickest.
        ("boundary_layer", (x0 - 0.03, y0 - 0.05), (x1 + 0.10, y1 + 0.08), 5),
        ("near_wake", (x0 - 0.10, y0 - 0.12), (x1 + 0.60, y1 + 0.15), 4),
        ("turning", (x0 - 0.40, y0 - 0.40), (x1 + 1.50, y1 + 0.40), 3),
    ]
    fluxel["refinement_regions"] = [
        {
            "name": name,
            "min": [lo[0], lo[1], z[0]],
            "max": [hi[0], hi[1], z[1]],
            "level": level,
        }
        for name, lo, hi, level in boxes
    ] + fluxel["refinement_regions"]
    data["simulator"]["control"]["output"]["output_dir"] = str(out)
    if end_time is not None:
        data["simulator"]["control"]["endTime"] = end_time
    return GridfoamConfig.model_validate(data)


Box = tuple[str, tuple[float, float], tuple[float, float], int]


def _surface_band(alpha: float) -> list[Box]:
    """Level-6 boxes ``BAND`` beyond each chord segment of the surface.

    One box over the whole airfoil would refine its interior and the
    corners far from the wall as well; short boxes that follow the
    contour keep the band near the surface.
    """
    local = airfoil_points()
    world = to_world(local, alpha)
    edges = np.linspace(0.0, 1.0, BAND_SEGMENTS + 1)
    boxes: list[Box] = []
    for name, side in (
        ("upper", local[:, 1] >= 0.0),
        ("lower", local[:, 1] < 0.0),
    ):
        for n, (start, stop) in enumerate(zip(edges, edges[1:], strict=False)):
            keep = side & (local[:, 0] >= start) & (local[:, 0] <= stop)
            if not keep.any():
                continue
            lo = world[keep].min(0) - BAND
            hi = world[keep].max(0) + BAND
            boxes.append(
                (
                    f"band_{name}_{n}",
                    (float(lo[0]), float(lo[1])),
                    (float(hi[0]), float(hi[1])),
                    6,
                )
            )
    return boxes


def _faces(state: StepResult, alpha: float) -> list[PatchFaces]:
    """The fluid sides of the immersed faces.

    Every cut face appears on both of its cells; the side whose cell lies
    inside the airfoil carries no flow (p = 0, U = 0) and is dropped.
    """
    grid = state.velocity.grid
    contour = MplPath(airfoil_points())
    sides = []
    for side in grid.patches[PATCH]:
        if not side.num_faces:
            continue
        centers = grid.cell_centers[side.adj_cells, :2].detach().cpu().numpy()
        fluid = ~contour.contains_points(to_airfoil(centers, alpha))
        if fluid.any():
            sides.append(
                _subset(side, torch.as_tensor(fluid, device=side.idx.device))
            )
    return sides


def _positions(side: PatchFaces, grid_centers: Tensor) -> np.ndarray:
    centers = grid_centers[side.adj_cells] + side.d_vec
    return centers[:, :2].detach().cpu().numpy()


def surface_pressure(state: StepResult, alpha: float) -> dict[str, np.ndarray]:
    """``Cp`` on every immersed face, with its airfoil-frame position."""
    grid = state.velocity.grid
    psi = require_boundary(state.pressure).psi
    xs, ys, cps = [], [], []
    for side in _faces(state, alpha):
        local = to_airfoil(_positions(side, grid.cell_centers), alpha)
        p = psi.boundary_side(side.kind, side.side)[side.idx]
        xs.append(local[:, 0])
        ys.append(local[:, 1])
        cps.append(p.detach().cpu().numpy() / (0.5 * SPEED**2))
    return {
        "x": np.concatenate(xs),
        "y": np.concatenate(ys),
        "cp": np.concatenate(cps),
    }


def skin_friction(
    state: StepResult, alpha: float
) -> list[dict[str, float | str]]:
    """Strip-averaged ``Cf`` (along the chord) and first-cell ``y+``.

    ``Cf`` is positive for attached flow on both surfaces, so a sign
    change marks separation.
    """
    velocity = state.velocity
    grid = velocity.grid
    gradient = grad(velocity, GradScheme.GAUSS_LINEAR)
    a = math.radians(alpha)
    chord = torch.tensor(
        [math.cos(a), -math.sin(a), 0.0],
        dtype=grid.dtype,
        device=grid.cell_centers.device,
    )
    sides = _faces(state, alpha)
    local = [
        to_airfoil(_positions(side, grid.cell_centers), alpha) for side in sides
    ]
    edges = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, N_STRIPS + 1)))
    rows: list[dict[str, float | str]] = []
    for surface, sign in (("upper", 1.0), ("lower", -1.0)):
        for start, stop in zip(edges, edges[1:], strict=False):
            strip = []
            for side, xy in zip(sides, local, strict=True):
                keep = (
                    (xy[:, 0] >= start)
                    & (xy[:, 0] < stop)
                    & (sign * xy[:, 1] >= 0.0)
                )
                if keep.any():
                    strip.append(
                        _subset(
                            side, torch.as_tensor(keep, device=side.idx.device)
                        )
                    )
            if not strip:
                continue
            loads = integrate_forces(
                strip,
                state.pressure,
                velocity,
                state.fields[NU_EFF],
                gradient,
                rho=1.0,
                center=torch.zeros(
                    3, dtype=grid.dtype, device=grid.cell_centers.device
                ),
                surface_integration=True,
            )
            area = float(sum(side.mag_Sf.sum() for side in strip))
            tau = float(loads.viscous_force @ chord) / area
            first = float(torch.cat([side.mag_d for side in strip]).mean())
            rows.append(
                {
                    "surface": surface,
                    "x": 0.5 * (start + stop),
                    "cf": tau / (0.5 * SPEED**2),
                    "y_plus": first * math.sqrt(abs(tau)) / NU,
                }
            )
    return rows


def _subset(side: PatchFaces, keep: Tensor) -> PatchFaces:
    """The faces of ``side`` selected by ``keep``."""
    idx = side.idx[keep]
    mask = torch.zeros_like(side.mask)
    mask[idx] = True
    return replace(
        side,
        mask=mask,
        idx=idx,
        adj_cells=side.adj_cells[keep],
        d_vec=side.d_vec[keep],
        mag_d=side.mag_d[keep],
        Sf=side.Sf[keep],
        mag_Sf=side.mag_Sf[keep],
        near_boundary=side.near_boundary[keep],
        anchor_id=side.anchor_id[keep],
        wall_normal=side.wall_normal[keep],
        half_width=side.half_width[keep],
    )


def run(
    alpha: float, end_time: int | None = None
) -> dict[str, float | int | bool]:
    out = alpha_dir(alpha)
    state = Runner(config(alpha, end_time)).run()
    if state.forces is None:
        raise SystemExit("forceCoeff produced no forces")
    coefficients = state.forces.coefficients
    summary = {
        "alpha": alpha,
        "cl": float(coefficients.Cl),
        "cd": float(coefficients.Cd),
        "steps": state.index,
        "converged": state.converged,
        "cells": state.velocity.grid.num_cells,
    }
    surface = surface_pressure(state, alpha)
    with (out / "surface.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "cp"])
        writer.writerows(
            zip(surface["x"], surface["y"], surface["cp"], strict=True)
        )
    strips = skin_friction(state, alpha)
    with (out / "strips.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["surface", "x", "cf", "y_plus"])
        writer.writeheader()
        writer.writerows(strips)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--alpha", type=float, nargs="+", default=list(ALPHAS))
    parser.add_argument(
        "--end-time",
        type=int,
        default=None,
        help="Override endTime (SIMPLE iterations) of case.yaml.",
    )
    args = parser.parse_args()
    for alpha in args.alpha:
        summary = run(alpha, args.end_time)
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
