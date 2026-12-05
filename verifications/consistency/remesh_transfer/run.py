"""What remeshing preserves: nearest-cell transfer between refined meshes.

A moving body is remeshed by building a new octree and copying every
cell value from the nearest old cell (``CellFieldTransfer``).  That copy
is bounded and keeps constants, but it is not a conservative
volume-overlap remap.  This case measures what it does to a smooth field
on the unit square (one cell thick, ``empty`` front and back) when the
refined box ``[0.25, 0.5]^2`` moves to ``[0.5, 0.75]^2``, on root meshes
of 16 to 128 cells:

* a constant field must arrive unchanged;
* no value may leave the range of the old values;
* the change of the total amount ``sum(q V)`` and the error against the
  exact field fall with the mesh, and their orders are reported;
* moving the box back and forth 20 times must not drift the total
  further than the first round trip does.

Run from the repository root:

    uv run python verifications/consistency/remesh_transfer/run.py
"""

from __future__ import annotations

import math
from pathlib import Path

import fluxel
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import NullFormatter
from torch import Tensor

from gridfoam.core.fields import CellField, CellFieldTransfer
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.meta.field_names import FieldName
from gridfoam.utils.dimensions import dimless

_MESHES = (16, 32, 64, 128)
_FROM = ((0.25, 0.25, 0.0), (0.5, 0.5, 0.1), 1)
_TO = ((0.5, 0.5, 0.0), (0.75, 0.75, 0.1), 1)
_CYCLES = 20
_CYCLE_CELLS = 32
_EMPTY = (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS)
_MIN_ORDER = 0.9
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "transfer.png"


def main() -> None:
    """Transfer on every mesh, then cycle the box on one mesh."""
    failed: list[str] = []
    rows = []
    for cells in _MESHES:
        source, target = _mesh(cells, _FROM), _mesh(cells, _TO)
        transfer = CellFieldTransfer(source, target)
        constant = transfer.map(
            _field(source, torch.full_like(_x(source), 2.5))
        )
        if not bool((constant.data == 2.5).all()):
            failed.append(f"constant changed on {cells} cells")
        old = _field(source, _exact(source))
        new = transfer.map(old)
        low, high = float(old.data.min()), float(old.data.max())
        if float(new.data.min()) < low or float(new.data.max()) > high:
            failed.append(f"values left the old range on {cells} cells")
        total = _total(old)
        change = abs(_total(new) - total) / abs(total)
        error = _l2(target, new.data - _exact(target))
        rows.append((1.0 / cells, change, error))
        print(
            f"N = {cells:>3}: cells {source.num_cells} -> {target.num_cells}  "
            f"total changes by {change:.2e}  L2 error {error:.2e}"
        )
    sizes = np.array([row[0] for row in rows])
    order_total = _slope(sizes, [row[1] for row in rows])
    order_error = _slope(sizes, [row[2] for row in rows])
    print(f"orders: total {order_total:.2f}, field error {order_error:.2f}")
    if order_total < _MIN_ORDER:
        failed.append(f"total change order {order_total:.2f}")
    if order_error < _MIN_ORDER:
        failed.append(f"field error order {order_error:.2f}")
    drift = _cycle()
    print(
        f"{_CYCLES} back-and-forth remeshes on {_CYCLE_CELLS} cells: "
        f"total drifts by {drift[-1]:+.2e}"
    )
    if abs(drift[-1]) > 2.0 * abs(drift[0]):
        failed.append("the total drifts further with every remesh")
    _plot(rows, drift)
    print(_PLOT)
    if failed:
        raise SystemExit("remesh transfer check failed: " + "; ".join(failed))


def _mesh(cells: int, box: tuple) -> IGrid:  # type: ignore[type-arg]
    """Unit square with one refined box."""
    domain = fluxel.BoundingBox((0.0, 0.0, 0.0), (1.0, 1.0, 0.1))
    manager = fluxel.FluxelManager(domain, (cells, cells, 1), 0)
    built = manager.build_axis_projected_mesh(
        mesh_path=None, target_level=1, refinement_regions=[box]
    )
    grid = AxisProjectedGrid.create(
        built, dtype=torch.float64, device=torch.device("cpu")
    )
    return grid.with_empty_patches(_EMPTY)


def _x(grid: IGrid) -> Tensor:
    return grid.cell_centers[:, 0]


def _exact(grid: IGrid) -> Tensor:
    """A smooth field with a peak inside both boxes."""
    x_coord, y_coord = grid.cell_centers[:, 0], grid.cell_centers[:, 1]
    return (
        torch.sin(math.pi * x_coord) * torch.sin(math.pi * y_coord)
        + 0.5 * x_coord
    )


def _field(grid: IGrid, data: Tensor) -> CellField:
    return CellField(grid, data, dimless, name=FieldName("q"))


def _total(field: CellField) -> float:
    return float((field.data * field.grid.cell_volumes).sum())


def _l2(grid: IGrid, error: Tensor) -> float:
    volume = grid.cell_volumes
    return float(torch.sqrt((error**2 * volume).sum() / volume.sum()))


def _cycle() -> list[float]:
    """Relative drift of the total over repeated back-and-forth remeshes."""
    first, second = _mesh(_CYCLE_CELLS, _FROM), _mesh(_CYCLE_CELLS, _TO)
    forward = CellFieldTransfer(first, second)
    backward = CellFieldTransfer(second, first)
    field = _field(first, _exact(first))
    initial = _total(field)
    drift = []
    for _ in range(_CYCLES):
        field = backward.map(forward.map(field))
        drift.append(_total(field) / initial - 1.0)
    return drift


def _slope(sizes: np.ndarray, values: list[float]) -> float:
    return float(np.polyfit(np.log(sizes), np.log(values), 1)[0])


def _plot(rows: list[tuple[float, float, float]], drift: list[float]) -> None:
    """Transfer errors against h, and the drift over repeated remeshes."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    sizes = np.array([row[0] for row in rows])
    left.loglog(
        sizes,
        [row[1] for row in rows],
        marker="o",
        label="|total change| / total",
    )
    left.loglog(
        sizes, [row[2] for row in rows], marker="s", label="L2 field error"
    )
    top = max(rows[0][1], rows[0][2])
    for order, style in ((1, "--"), (2, ":")):
        left.loglog(
            sizes,
            top * 1.3 * (sizes / sizes[0]) ** order,
            color="grey",
            linestyle=style,
            linewidth=1.0,
            label=f"slope {order}",
        )
    left.set_xlabel("root cell size h")
    left.set_ylabel("relative error")
    left.xaxis.set_minor_formatter(NullFormatter())
    left.set_title("One remesh, box moved by a quarter")
    left.legend(fontsize="small")
    left.grid(True, which="both", alpha=0.3)
    right.plot(np.arange(1, len(drift) + 1), drift, marker="o")
    right.axhline(0.0, color="grey", linewidth=0.8)
    right.set_xlabel("back-and-forth remeshes")
    right.set_ylabel("relative change of the total")
    right.set_title(f"Repeated remeshing, {_CYCLE_CELLS} root cells")
    right.grid(True, alpha=0.3)
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
