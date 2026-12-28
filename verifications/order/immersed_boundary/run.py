"""Observed order of the axis-projected immersed boundary.

The axis-projected grid does not split cells into fluid and solid: every
region cut off by an immersed surface is solved, with the wall condition
on each side.  Both problems below therefore have an exact solution in
*every* region, and every region is scored.  Both use ``Gauss linear
orthogonal`` on uniform one-cell-thick meshes.

* **Plane walls at any offset.**  ``nu d^2u/dy^2 = -G`` everywhere, with
  ``u = 0`` on two immersed walls ``y = a, b`` and on the domain ends
  ``y = 0, H``.  Each of the three regions holds its own parabola.  The
  walls sit a fraction ``theta`` of a cell past a cell face, for several
  ``theta`` and ``N = 10 ... 80`` cells across the channel.  The force
  integration on the lower wall is checked side by side: the channel
  side carries ``nu (b - a)``, the side facing the domain end ``nu a``,
  and the patch total their sum.
* **Curved walls.**  ``laplacian(T) = 0`` with ``T = 1`` on an immersed
  circle ``r = R1`` and ``T = 0`` on a circle ``r = R2`` and on the box.
  The annulus holds ``T = ln(r/R2) / ln(R1/R2)``, the disc ``T = 1`` and
  the corners ``T = 0``.  The heat rate through the inner circle from the
  annulus side is measured on root meshes of ``16 ... 512`` cells.
* **Curved Neumann wall.**  The same annulus with the outer circle held
  at the exact outward gradient ``dT/dr = 1 / (R2 ln(R1/R2))`` instead of
  ``T = 0``.  The gradient is normal to the wall; a cut face projects it
  on its axis, ``|n . e_axis| dT/dr``, so the flux summed over the cut
  faces equals the wall area times the gradient.  The annulus and disc
  keep their exact fields and the inner heat rate its exact value; the
  corners, bounded by the box and the Neumann circle, have no closed form
  and are not scored.

Cut-cell geometry changes irregularly from mesh to mesh, so the curved
case is judged by the least-squares slope over all meshes.

Run from the repository root:

    uv run python -m verifications.order.immersed_boundary.run
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import torch
from matplotlib.ticker import NullFormatter
from torch import Tensor
from verifications._common import box_grid, save_figure
from verifications._report import write_table

from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    NeumannBC,
    NoSlipBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.laplacian import laplacian
from gridfoam.fv.operators.sn_grad import sn_grad
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import FvSchemesConfig, KrylovSolverConfig, PatchName
from gridfoam.meta.config.post_process import ForceCoeffConfig
from gridfoam.meta.enums import (
    DomainBoundaryPatch,
    FaceSide,
    LaplacianScheme,
    PreconditionerType,
    SnGradScheme,
    SolverType,
)
from gridfoam.meta.field_names import (
    NU_EFF,
    PRESSURE,
    TEMPERATURE,
    VELOCITY,
    FieldName,
)
from gridfoam.post.forces.evaluator import ForceEvaluator
from gridfoam.post.forces.integration import integrate_forces
from gridfoam.utils.dimensions import (
    dimKinematicPressure,
    dimTemperature,
    dimVelocity,
    dimViscosity,
)

_SCHEME = LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL
_SOLVER = KrylovSolverConfig(
    solver=SolverType.PCG,
    preconditioner=PreconditionerType.DIAGONAL,
    tolerance=1e-13,
    relTol=0.0,
    maxIter=20000,
)
_DEPTH = 0.1

# Plane walls.  G = 2 nu makes each profile (y - y0)(y1 - y) and the wall
# shear stress nu (y1 - y0): 1 in the channel.
_NU = 1.0
_DRIVE = 2.0
_CHANNEL_CELLS = (10, 20, 40, 80)
_OFFSETS = (0.001, 0.05, 0.25, 0.5, 0.75, 0.999)
_SWEEP_CELLS = 20
_SWEEP = tuple((index + 0.5) / 40 for index in range(40))
_SLAB_EMPTY = (
    DomainBoundaryPatch.X_MINUS,
    DomainBoundaryPatch.X_PLUS,
    DomainBoundaryPatch.Z_MINUS,
    DomainBoundaryPatch.Z_PLUS,
)

# Curved walls.
_R1, _R2 = 0.3, 0.8
_BOX_CELLS = (16, 32, 64, 128, 256, 512)
_FACETS = 4096
_ANNULUS_EMPTY = (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS)

# Acceptance.
_PLANE_FIELD_ORDER = 1.9
_PLANE_SHEAR_ORDER = 0.9
_PLANE_SHEAR_ERROR = 0.02  # relative, on the finest channel
# Two-point wall gradient: about h/2 at worst, so 2.5 % on 20 cells.
_SWEEP_SHEAR_ERROR = 0.06
_CURVED_FIELD_ORDER = 1.3
_CURVED_HEAT_ORDER = 1.7
_CURVED_HEAT_ERROR = 1e-4  # relative, on the finest box

_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "convergence.png"


@dataclass(frozen=True)
class PlaneResult:
    """Errors of one channel.

    ``peak`` covers all three regions.  ``shear`` is the error of the
    channel-side wall shear stress, ``outer`` that of the side facing the
    domain end, and ``total`` that of the whole patch.
    """

    peak: float
    shear: float
    outer: float
    total: float


@dataclass(frozen=True)
class CurvedResult:
    """Errors of one annulus."""

    peak: float
    l2: float
    heat: float


def main() -> None:
    """Run both studies, check the orders and plot."""
    failed: list[str] = []
    plane = {
        theta: [_plane(cells, theta) for cells in _CHANNEL_CELLS]
        for theta in _OFFSETS
    }
    sizes = np.array([1.0 / cells for cells in _CHANNEL_CELLS])
    for theta, results in plane.items():
        field = _slope(sizes, [result.peak for result in results])
        shear = _slope(sizes, [abs(result.shear) for result in results])
        print(
            f"plane theta {theta:5.3f}: max |u| "
            + " ".join(f"{result.peak:.2e}" for result in results)
            + f" (order {field:.2f}); channel-side shear "
            + " ".join(f"{result.shear:+.4f}" for result in results)
            + f" (order {shear:.2f}); outer side "
            + " ".join(f"{result.outer:+.4f}" for result in results)
            + "; total "
            + " ".join(f"{result.total:+.4f}" for result in results)
        )
        if field < _PLANE_FIELD_ORDER:
            failed.append(f"plane field order {field:.2f} at {theta}")
        if shear < _PLANE_SHEAR_ORDER:
            failed.append(f"wall shear order {shear:.2f} at {theta}")
        finest = results[-1]
        if max(abs(finest.shear), abs(finest.outer)) > _PLANE_SHEAR_ERROR:
            failed.append(f"wall shear error on {_CHANNEL_CELLS[-1]} cells")
        if abs(finest.total - finest.shear - finest.outer) > 1e-10:
            failed.append("patch total is not the sum of its two sides")
    sweep = [_plane(_SWEEP_CELLS, theta) for theta in _SWEEP]
    worst = max(max(abs(r.shear), abs(r.outer)) for r in sweep)
    print(f"offset sweep: largest wall shear error {worst:.4f}")
    if worst > _SWEEP_SHEAR_ERROR:
        failed.append(f"wall shear jumps to {worst:.3f} in the offset sweep")

    curved = [_curved(cells) for cells in _BOX_CELLS]
    failed += _check_curved("curved", curved)
    neumann = [_curved(cells, neumann=True) for cells in _BOX_CELLS]
    failed += _check_curved("curved Neumann", neumann)

    if failed:
        raise SystemExit("immersed boundary check failed: " + "; ".join(failed))
    _refined_study(curved)
    _plot(plane, sweep, curved, neumann)
    print(_PLOT)


def _refined_study(uniform: list[CurvedResult]) -> None:
    """Compare orthogonal diffusion on curved cuts with and without AMR."""
    cells = _BOX_CELLS[:4]
    refined = [_curved(n, refined=True) for n in cells]
    spacing = 2 / np.array(cells)
    rows = []
    figure, axes = plt.subplots(1, 2, figsize=(9, 4))
    for label, results, marker in (
        ("Uniform", uniform[: len(cells)], "o"),
        ("Refined", refined, "s"),
    ):
        for axis, quantity, values in (
            (axes[0], "L2 temperature", [r.l2 for r in results]),
            (axes[1], "Relative heat rate", [abs(r.heat) for r in results]),
        ):
            order = _slope(spacing, values)
            if not (order >= 0.9 and values[-1] < 1e-3):
                raise SystemExit(f"{label} {quantity} no longer converges")
            axis.loglog(spacing, values, marker=marker, label=label)
            axis.set(xlabel="Root cell width", ylabel=quantity + " error")
            axis.legend()
            rows.append([label, quantity, f"{order:.2f}", f"{values[-1]:.3g}"])
    path = _PLOT.with_name("refinement.png")
    save_figure(figure, path)
    write_table(path, ["Mesh", "Quantity", "Order", "Error at N = 128"], rows)


def _check_curved(name: str, results: list[CurvedResult]) -> list[str]:
    """Print one curved study and return its failed checks."""
    boxes = np.array([2.0 / cells for cells in _BOX_CELLS])
    orders = {
        "max": _slope(boxes, [result.peak for result in results]),
        "L2": _slope(boxes, [result.l2 for result in results]),
        "heat": _slope(boxes, [abs(result.heat) for result in results]),
    }
    for cells, result in zip(_BOX_CELLS, results, strict=True):
        print(
            f"{name} N = {cells:>3}: max |T| {result.peak:.3e}  "
            f"L2 {result.l2:.3e}  heat rate {result.heat:+.3e}"
        )
    print(
        f"{name} least-squares order: "
        + "  ".join(f"{key} {value:.2f}" for key, value in orders.items())
    )
    failed = []
    if min(orders["max"], orders["L2"]) < _CURVED_FIELD_ORDER:
        failed.append(f"{name} field order")
    if orders["heat"] < _CURVED_HEAT_ORDER:
        failed.append(f"{name} heat-rate order")
    if abs(results[-1].heat) > _CURVED_HEAT_ERROR:
        failed.append(f"{name} heat-rate error")
    return failed


# ---------------------------------------------------------------------------
# Plane walls
# ---------------------------------------------------------------------------
def _plane(cells: int, theta: float) -> PlaneResult:
    """Channel of ``cells`` cells whose walls sit ``theta`` into a cell.

    Two solid cells lie below the lower wall and two above the upper one.
    Both walls are cut alike because the channel height is one.
    """
    spacing = 1.0 / cells
    lower = (2.0 + theta) * spacing
    upper = lower + 1.0
    height = (cells + 5) * spacing
    stl = _slab("lower", -0.5, lower) + _slab("upper", upper, height + 0.5)
    grid = box_grid(
        (1, cells + 5, 1), (_DEPTH, height, _DEPTH), empty=_SLAB_EMPTY, stl=stl
    )
    walls: tuple[PatchName, ...] = (
        DomainBoundaryPatch.Y_MINUS,
        DomainBoundaryPatch.Y_PLUS,
        "lower",
        "upper",
    )
    zero = torch.zeros(())
    patches = _patches(_SLAB_EMPTY, dict.fromkeys(walls, DirichletBC(zero)))
    speed = correct_boundary(
        CellField.zeros(
            grid, dimVelocity, name=FieldName("u")
        ).with_boundary_conditions(patches)
    )
    # The drive acts in every cell: no cell is classified as solid.
    source = -_DRIVE * grid.cell_volumes
    values = _solve(laplacian(_NU, speed, _SCHEME).add_source(source), speed)
    y_coord = grid.cell_centers[:, 1]
    exact = _piecewise_parabola(y_coord, (0.0, lower, upper, height))
    peak = float((values - exact).abs().max())
    channel, outer = _wall_shear(grid, values, walls)
    return PlaneResult(
        peak=peak,
        shear=channel - (upper - lower) * _NU,
        outer=outer - lower * _NU,
        total=channel + outer - (upper - lower + lower) * _NU,
    )


def _piecewise_parabola(
    y_coord: Tensor, walls: tuple[float, float, float, float]
) -> Tensor:
    """``G/(2 nu) (y - y0)(y1 - y)`` between each pair of adjacent walls."""
    exact = torch.zeros_like(y_coord)
    for bottom, top in zip(walls, walls[1:], strict=False):
        inside = (y_coord > bottom) & (y_coord < top)
        exact = torch.where(
            inside,
            _DRIVE / (2.0 * _NU) * (y_coord - bottom) * (top - y_coord),
            exact,
        )
    return exact


def _wall_shear(
    grid: IGrid, speed: Tensor, walls: tuple[PatchName, ...]
) -> tuple[float, float]:
    """Shear stress on the two sides of the lower wall.

    Each side of the patch is integrated on its own with
    ``integrate_forces``; ``ForceEvaluator`` on the whole patch must
    return their sum.
    """
    data = torch.zeros(grid.num_cells, 3, dtype=grid.dtype)
    data[:, 0] = speed
    velocity = correct_boundary(
        CellField(
            grid, data, dimVelocity, name=VELOCITY
        ).with_boundary_conditions(
            _patches(_SLAB_EMPTY, dict.fromkeys(walls, NoSlipBC()))
        )
    )
    free = _patches(
        _SLAB_EMPTY, {name: ZeroGradientBC() for name in grid.patches}
    )
    pressure = correct_boundary(
        CellField.zeros(
            grid, dimKinematicPressure, name=PRESSURE
        ).with_boundary_conditions(free)
    )
    viscosity = correct_boundary(
        CellField.uniform(
            grid, _NU, dimViscosity, name=NU_EFF
        ).with_boundary_conditions(free)
    )
    scheme = _schemes()
    gradient = scheme.fvc.grad(velocity)
    area = _DEPTH * _DEPTH
    channel = outer = 0.0
    for side in grid.patches["lower"]:
        loads = integrate_forces(
            [side],
            pressure,
            velocity,
            viscosity,
            gradient,
            rho=1.0,
            center=torch.zeros(3, dtype=grid.dtype),
            surface_integration=True,
        )
        stress = float(loads.viscous_force[0]) / area
        # Fluxel puts the owner on the minus side, so the neighbour side
        # of the lower wall faces the channel, even for a cell whose
        # center lies on the wall.
        if side.side is FaceSide.NEIGHBOUR:
            channel += stress
        else:
            outer += stress
    config = ForceCoeffConfig.model_validate(
        {
            "patches": ["lower"],
            "rho": 1.0,
            "magUInf": 1.0,
            "Aref": 1.0,
            "lRef": 1.0,
            "local_coord": {
                "drag_dir": [1.0, 0.0, 0.0],
                "lift_dir": [0.0, 1.0, 0.0],
                "center_of_rotation": [0.0, 0.0, 0.0],
            },
        }
    )
    total = ForceEvaluator(grid, config, scheme).evaluate(
        pressure, velocity, viscosity, time=0.0
    )
    whole = float(total.loads.viscous_force[0]) / area
    if abs(whole - channel - outer) > 1e-10:
        raise RuntimeError("ForceEvaluator does not sum the two sides")
    return channel, outer


def _slab(name: str, bottom: float, top: float) -> str:
    """ASCII STL of a slab spanning the column in ``x`` and ``z``."""
    low, high = -0.1, 0.2
    corners = [
        (x, y, z)
        for z in (low, high)
        for y in (bottom, top)
        for x in (low, high)
    ]
    # Corner index = x + 2 y + 4 z over the low/high choices.
    triangles = (
        (0, 3, 1), (0, 2, 3), (4, 5, 7), (4, 7, 6),
        (0, 1, 5), (0, 5, 4), (2, 6, 7), (2, 7, 3),
        (1, 3, 7), (1, 7, 5), (0, 4, 6), (0, 6, 2),
    )  # fmt: skip
    return _stl(name, np.asarray(corners), np.asarray(triangles))


# ---------------------------------------------------------------------------
# Curved walls
# ---------------------------------------------------------------------------
def _curved(
    cells: int, *, neumann: bool = False, refined: bool = False
) -> CurvedResult:
    """Annulus between two immersed circles on ``cells`` x ``cells``.

    ``neumann`` holds the outer circle at the exact outward gradient
    instead of ``T = 0`` and scores only the disc and the annulus.
    """
    stl = _circle("inner", _R1) + _circle("outer", _R2)
    grid = box_grid(
        (cells, cells, 1),
        (1.0, 1.0, _DEPTH),
        lower=(-1.0, -1.0, 0.0),
        empty=_ANNULUS_EMPTY,
        stl=stl,
        target_level=int(refined),
        refinement_regions=(
            [((-0.5, -0.5, 0.0), (0.5, 0.5, _DEPTH), 1)] if refined else []
        ),
    )
    zero, one = torch.zeros(()), torch.ones(())
    fixed: dict[PatchName, BoundaryCondition] = {
        patch: DirichletBC(zero)
        for patch in (
            DomainBoundaryPatch.X_MINUS,
            DomainBoundaryPatch.X_PLUS,
            DomainBoundaryPatch.Y_MINUS,
            DomainBoundaryPatch.Y_PLUS,
        )
    }
    fixed["inner"] = DirichletBC(one)
    fixed["outer"] = (
        NeumannBC(torch.tensor(1.0 / (_R2 * math.log(_R1 / _R2))))
        if neumann
        else DirichletBC(zero)
    )
    temperature = correct_boundary(
        CellField.zeros(
            grid, dimTemperature, name=TEMPERATURE
        ).with_boundary_conditions(_patches(_ANNULUS_EMPTY, fixed))
    )
    values = _solve(laplacian(1.0, temperature, _SCHEME), temperature)
    temperature = correct_boundary(temperature.with_data(values))
    centers = grid.cell_centers
    radius = torch.hypot(centers[:, 0], centers[:, 1])
    annulus = (radius > _R1) & (radius < _R2)
    # Disc, annulus and corners are all solved; each has an exact field.
    exact = torch.where(
        radius <= _R1,
        torch.ones_like(radius),
        torch.where(
            radius >= _R2,
            torch.zeros_like(radius),
            torch.log(radius / _R2) / math.log(_R1 / _R2),
        ),
    )
    error = values - exact
    volume = grid.cell_volumes
    if neumann:
        scored = radius < _R2
        error, volume = error[scored], volume[scored]
    l2 = float(torch.sqrt((error**2 * volume).sum() / volume.sum()))
    exact_heat = 2.0 * math.pi * _DEPTH / math.log(_R2 / _R1)
    heat = _heat_rate(grid, temperature, annulus)
    return CurvedResult(
        peak=float(error.abs().max()),
        l2=l2,
        heat=(abs(heat) - exact_heat) / exact_heat,
    )


def _heat_rate(grid: IGrid, temperature: CellField, annulus: Tensor) -> float:
    """``sum(snGrad(T) |Sf|)`` over the annulus side of the inner circle."""
    normal = sn_grad(temperature, SnGradScheme.ORTHOGONAL)
    total = 0.0
    for side in grid.patches["inner"]:
        values = normal.on_patch(side)
        keep = annulus[side.adj_cells]
        total += float((values * side.mag_Sf)[keep].sum())
    return total


def _circle(name: str, radius: float) -> str:
    """Open cylinder whose ends lie outside the slab ``0 < z < 0.1``."""
    surface = pv.Cylinder(
        center=(0.0, 0.0, 0.5 * _DEPTH),
        direction=(0.0, 0.0, 1.0),
        radius=radius,
        height=3.0 * _DEPTH,
        resolution=_FACETS,
        capping=False,
    ).triangulate()
    triangles = surface.faces.reshape(-1, 4)[:, 1:]
    return _stl(name, np.asarray(surface.points), triangles)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _patches(
    empty: tuple[DomainBoundaryPatch, ...],
    conditions: dict[PatchName, BoundaryCondition],
) -> dict[PatchName, BoundaryCondition]:
    """``conditions`` plus ``empty`` on the one-cell directions."""
    return {**conditions, **{patch: EmptyBC() for patch in empty}}


def _solve(matrix: FvMatrix, field: CellField) -> Tensor:
    """One linear solve with the cells on a wall held at the wall value.

    The case solvers impose those cells through ``solve_relaxed``; this
    script assembles its own matrices, so it imposes them here.
    """
    boundary = field.boundary
    assert boundary is not None and boundary.values is not None
    matrix = matrix.with_fixed_values(
        boundary.values.fixed_cells, boundary.values.fixed_values
    )
    values, performance = solve(matrix, _SOLVER, field.data)
    if not performance.converged:
        raise RuntimeError(f"{field.name} did not converge")
    return values


def _schemes() -> FvDiscretization:
    """Schemes read by the force integration."""
    return FvDiscretization(
        FvSchemesConfig.model_validate(
            {
                "ddtSchemes": {"default": "steadyState"},
                "gradSchemes": {"default": "Gauss linear"},
                "divSchemes": {"default": "Gauss linear"},
                "laplacianSchemes": {"default": "Gauss linear orthogonal"},
                "interpolationSchemes": {"default": "linear"},
                "snGradSchemes": {"default": "orthogonal"},
            }
        )
    )


def _stl(name: str, points: np.ndarray, triangles: np.ndarray) -> str:
    """ASCII STL solid called ``name``, so its faces form one patch."""
    lines = [f"solid {name}"]
    for triangle in triangles:
        lines += ["  facet normal 0 0 0", "    outer loop"]
        lines += [
            "      vertex {:.17g} {:.17g} {:.17g}".format(*points[index])
            for index in triangle
        ]
        lines += ["    endloop", "  endfacet"]
    lines.append(f"endsolid {name}")
    return "\n".join(lines) + "\n"


def _slope(sizes: np.ndarray, errors: list[float]) -> float:
    """Least-squares slope of ``log(error)`` against ``log(size)``."""
    values = np.maximum(np.asarray(errors), 1e-300)
    return float(np.polyfit(np.log(sizes), np.log(values), 1)[0])


def _plot(
    plane: dict[float, list[PlaneResult]],
    sweep: list[PlaneResult],
    curved: list[CurvedResult],
    neumann: list[CurvedResult],
) -> None:
    """Plane-wall errors, offset sweep, and the two curved-wall studies."""
    figure, panels = plt.subplots(2, 2, figsize=(10, 8.5))
    axes = panels.ravel()
    sizes = np.array([1.0 / cells for cells in _CHANNEL_CELLS])
    axis = axes[0]
    for theta, results in plane.items():
        if theta == 0.5:
            continue
        (line,) = axis.loglog(
            sizes,
            [result.peak for result in results],
            marker="o",
            label=f"{theta}",
        )
        axis.loglog(
            sizes,
            [abs(result.shear) for result in results],
            marker="s",
            linestyle="--",
            color=line.get_color(),
        )
    _guides(axis, sizes, 3e-2)
    axis.set_xlabel("cell size h / channel height")
    axis.set_ylabel("error")
    axis.set_title("Plane wall · velocity (solid), shear (dashed)")
    axis.legend(fontsize="small", loc="lower right", title="wall offset theta")

    axis = axes[1]
    thetas = np.asarray(_SWEEP)
    axis.plot(
        thetas, [result.peak for result in sweep], marker=".", label="max |u|"
    )
    axis.plot(
        thetas,
        [result.shear for result in sweep],
        marker=".",
        label="channel side, tau_w - 1",
    )
    axis.plot(
        thetas,
        [result.outer for result in sweep],
        marker=".",
        label="outer side, tau_w - a",
    )
    axis.plot(
        thetas,
        [result.total for result in sweep],
        color="black",
        linewidth=1.5,
        label="both sides, total",
    )
    axis.axhline(0.0, color="gray", linewidth=0.8)
    axis.set_xlabel("wall offset theta (cell widths)")
    axis.set_ylabel("error")
    axis.set_title(f"Offset sweep, {_SWEEP_CELLS} cells across")
    axis.legend(fontsize="small")

    boxes = np.array([2.0 / cells for cells in _BOX_CELLS])
    for axis, results, title in (
        (axes[2], curved, "Outer circle · fixed value"),
        (axes[3], neumann, "Outer circle · fixed gradient"),
    ):
        for values, label in (
            ([result.peak for result in results], "max |T|"),
            ([result.l2 for result in results], "L2 |T|"),
            (
                [abs(result.heat) for result in results],
                "|heat rate| (relative)",
            ),
        ):
            axis.loglog(boxes, values, marker="o", label=label)
        _guides(axis, boxes, 2e-2)
        axis.set_xlabel("cell size h")
        axis.set_ylabel("error")
        axis.set_title(title)
        axis.legend(fontsize="small", loc="lower right")
    for axis in axes:
        axis.grid(True, which="both", alpha=0.3)
    for axis in (axes[0], axes[2], axes[3]):
        axis.xaxis.set_minor_formatter(NullFormatter())
    figure.tight_layout()
    save_figure(figure, _PLOT)


def _guides(axis: plt.Axes, sizes: np.ndarray, top: float) -> None:
    """Slope-1 and slope-2 reference lines through ``top``."""
    for order, style in ((1, "--"), (2, ":")):
        axis.loglog(
            sizes,
            top * (sizes / sizes[0]) ** order,
            color="gray",
            linestyle=style,
            linewidth=1.0,
            label=f"slope {order}",
        )


if __name__ == "__main__":
    main()
