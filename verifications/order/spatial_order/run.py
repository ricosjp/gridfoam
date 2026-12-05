"""Observed spatial order of the Laplacian on uniform and refined octrees.

Method of manufactured solutions on the unit cube:

    -laplacian(psi) = 3 pi^2 sin(pi x) sin(pi y) sin(pi z),  psi = 0 on the
    boundary,

so ``psi = sin(pi x) sin(pi y) sin(pi z)``.  The 2-D series drop the
``z`` factor and use a one-cell-thick mesh with ``empty`` front and back.
Each series is solved on root meshes of ``8, 16, 32, 48`` cells per side:

* ``uniform``: no refinement, ``Gauss linear orthogonal``;
* ``refined``: the central box ``[0.25, 0.75]^3`` is split once, so
  every root mesh carries 2:1 hanging faces on a fixed surface.  The
  three ``snGrad`` variants are compared.  ``corrected`` repeats the
  solve until the explicit hanging-face correction stops changing, as
  ``nNonOrthogonalCorrectors`` would;
* ``2-D refined``: the square ``[0.25, 0.75]^2`` is split once.  Fluxel
  also splits the thickness; ``with_empty_patches`` merges each stack
  back into one cell before the solve.

Uniform meshes and the converged ``corrected`` scheme must reach second
order; ``orthogonal`` and ``uncorrected`` must reach at least first
order in L2 on the refined meshes.

Run from the repository root:

    uv run python verifications/order/spatial_order/run.py
"""

from __future__ import annotations

import math
from pathlib import Path

import fluxel
import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import NullFormatter

from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.operators.laplacian import laplacian
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import KrylovSolverConfig, PatchName
from gridfoam.meta.enums import (
    DomainBoundaryPatch,
    LaplacianScheme,
    PreconditionerType,
    SolverType,
)
from gridfoam.meta.field_names import FieldName
from gridfoam.utils.dimensions import dimless

_MESHES = (8, 16, 32, 48)
_REFINED_BOX = ((0.25, 0.25, 0.25), (0.75, 0.75, 0.75), 1)
_REFINED_SQUARE = ((0.25, 0.25, 0.0), (0.75, 0.75, 0.1), 1)
_SPANWISE = (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS)
_CORRECTORS = 30
_CORRECTOR_TOL = 1e-10
# Label, mesh kind, scheme, smallest accepted (L2, Linf) order on the
# finest pair.
_SERIES = (
    (
        "uniform, orthogonal",
        "uniform",
        LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL,
        (1.9, 1.9),
    ),
    (
        "refined, orthogonal",
        "refined",
        LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL,
        (0.9, 0.0),
    ),
    (
        "refined, uncorrected",
        "refined",
        LaplacianScheme.GAUSS_LINEAR_UNCORRECTED,
        (0.9, 0.0),
    ),
    (
        "refined, corrected",
        "refined",
        LaplacianScheme.GAUSS_LINEAR_CORRECTED,
        (1.9, 1.9),
    ),
    (
        "2-D refined, orthogonal",
        "refined-2d",
        LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL,
        (0.9, 0.0),
    ),
    (
        "2-D refined, corrected",
        "refined-2d",
        LaplacianScheme.GAUSS_LINEAR_CORRECTED,
        (1.9, 1.9),
    ),
)
_SOLVER = KrylovSolverConfig(
    solver=SolverType.PCG,
    preconditioner=PreconditionerType.DIAGONAL,
    tolerance=1e-12,
    relTol=0.0,
    maxIter=5000,
)
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "convergence.png"


def main() -> None:
    """Solve every series on every mesh and check the observed orders."""
    results: dict[str, list[tuple[float, float]]] = {}
    failed = []
    for label, kind, scheme, (min_l2, min_max) in _SERIES:
        results[label] = []
        for cells in _MESHES:
            grid = _mesh(cells, kind)
            l2, peak, correctors = _error(grid, scheme)
            results[label].append((l2, peak))
            print(
                f"{label:>23}  N = {cells:>2}  cells {grid.num_cells:>6}  "
                f"L2 {l2:.3e}  max {peak:.3e}  correctors {correctors}"
            )
        order_l2, order_max = _order(results[label], _MESHES)
        print(
            f"{label:>23}  finest-pair order "
            f"L2 {order_l2:.2f}  max {order_max:.2f}"
        )
        if order_l2 < min_l2 or order_max < min_max:
            failed.append(label)
    if failed:
        raise SystemExit(
            "spatial order below expectation: " + ", ".join(failed)
        )
    _plot(results)
    print(_PLOT)


def _mesh(cells: int, kind: str) -> IGrid:
    """Unit cube or one-cell-thick square, optionally refined."""
    flat = kind == "refined-2d"
    upper = (1.0, 1.0, 0.1) if flat else (1.0, 1.0, 1.0)
    domain = fluxel.BoundingBox((0.0, 0.0, 0.0), upper)
    resolution = (cells, cells, 1 if flat else cells)
    manager = fluxel.FluxelManager(domain, resolution, 0)
    region = _REFINED_SQUARE if flat else _REFINED_BOX
    built = manager.build_axis_projected_mesh(
        mesh_path=None,
        target_level=0 if kind == "uniform" else 1,
        refinement_regions=[] if kind == "uniform" else [region],
    )
    grid = AxisProjectedGrid.create(
        built, dtype=torch.float64, device=torch.device("cpu")
    )
    return grid.with_empty_patches(_SPANWISE) if flat else grid


def _error(grid: IGrid, scheme: LaplacianScheme) -> tuple[float, float, int]:
    """Volume-weighted L2 and maximum error, and correctors used."""
    zero = torch.zeros((), dtype=grid.dtype)
    flat = grid.collapse_map is not None
    patches: dict[PatchName, BoundaryCondition] = {
        patch: EmptyBC() if flat and patch in _SPANWISE else DirichletBC(zero)
        for patch in grid.patches
    }
    field = correct_boundary(
        CellField.zeros(
            grid, dimless, name=FieldName("psi")
        ).with_boundary_conditions(patches)
    )
    dims = 2 if flat else 3
    exact = torch.sin(math.pi * grid.cell_centers[:, :dims]).prod(dim=1)
    source = -dims * math.pi**2 * exact * grid.cell_volumes
    corrected = scheme.sn_grad.is_corrected()
    correctors = -1
    change = math.inf
    # Without a correction one solve is exact; otherwise repeat the solve
    # with the correction re-evaluated until it stops moving the answer.
    while change >= _CORRECTOR_TOL and (corrected or correctors < 0):
        if correctors >= _CORRECTORS:
            raise RuntimeError("hanging-face correction did not settle")
        matrix = laplacian(1.0, field, scheme).add_source(source)
        values, performance = solve(matrix, _SOLVER)
        if not performance.converged:
            raise RuntimeError(f"{scheme.value} did not converge")
        change = float((values - field.data).abs().max())
        field = correct_boundary(field.with_data(values))
        correctors += 1
    error = field.data - exact
    volume = grid.cell_volumes
    l2 = float(torch.sqrt((error**2 * volume).sum() / volume.sum()))
    return l2, float(error.abs().max()), correctors


def _order(
    errors: list[tuple[float, float]], meshes: tuple[int, ...]
) -> tuple[float, float]:
    """Observed (L2, max) order between the two finest meshes."""
    ratio = math.log(meshes[-1] / meshes[-2])
    (l2_coarse, max_coarse), (l2_fine, max_fine) = errors[-2], errors[-1]
    return (
        math.log(l2_coarse / l2_fine) / ratio,
        math.log(max_coarse / max_fine) / ratio,
    )


def _plot(results: dict[str, list[tuple[float, float]]]) -> None:
    """L2 and maximum error against root cell size, two panels."""
    sizes = torch.tensor([1.0 / cells for cells in _MESHES]).numpy()
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), sharex=True)
    markers = ("o", "s", "^", "D", "v", "P")
    for panel, (axis, title) in enumerate(
        zip(axes, ("volume-weighted L2 error", "maximum error"), strict=True)
    ):
        for (label, values), marker in zip(
            results.items(), markers, strict=True
        ):
            axis.loglog(
                sizes,
                [value[panel] for value in values],
                marker=marker,
                label=label,
            )
        top = max(values[0][panel] for values in results.values())
        for order, style in ((1, "--"), (2, ":")):
            axis.loglog(
                sizes,
                top * 1.4 * (sizes / sizes[0]) ** order,
                color="grey",
                linestyle=style,
                linewidth=1.0,
                label=f"slope {order}",
            )
        axis.set_xlabel("root cell size h")
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.set_title(title)
        axis.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("|psi - psi_exact|")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="center right", fontsize="small", frameon=False
    )
    figure.suptitle("Manufactured Poisson problem (3-D unless marked 2-D)")
    figure.tight_layout(rect=(0.0, 0.0, 0.8, 1.0))
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
