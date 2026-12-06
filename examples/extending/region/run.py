"""Average fields over a cylinder of cells.

Interface
    ``IRegion`` (post layer): ``select(grid)`` returns the
    ``CellSelection`` of cells whose centres lie in the shape.
Where it plugs in
    ``Runner(config, regions={"core": region})`` names the region for the
    YAML ``regionStatistics`` block, whose queries may give a name in
    place of a box. The runner selects the cells on each grid, writes
    the results to ``regions.csv`` and returns them, autograd intact, in
    ``RunState.regions``. The reductions ``region_mean`` and friends also
    take ``region.select(grid)`` directly.
What it computes
    A cylinder along ``z`` through the centre of the lid-driven cavity:
    its selected volume against ``pi r^2 h``, the mean of the ``x``
    coordinate, and the mean speed inside it after each step.

Run from the repository root::

    uv run python -m examples.extending.region.run
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import final, override

import torch
import yaml

from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.config.base import Float3
from gridfoam.meta.field_names import PRESSURE
from gridfoam.post.regions import CellSelection, IRegion, region_mean
from gridfoam.runner import CaseMesh, Runner

_CAVITY = Path(__file__).parents[2] / "cavity" / "gridfoam" / "case.yaml"
_CENTRE: Float3 = (0.05, 0.05, 0.0)
_DEPTH = 0.01


@final
@dataclass(frozen=True)
class CylinderRegion(IRegion):
    """Infinite circular cylinder, selected by cell centres.

    Attributes
    ----------
    point : Float3
        A point on the axis.
    axis : Float3
        Axis direction, not necessarily of unit length.
    radius : float
        Radius; centres on the surface are included.
    """

    point: Float3
    axis: Float3
    radius: float

    def __post_init__(self) -> None:
        if self.radius <= 0 or math.hypot(*self.axis) == 0:
            raise ValueError("cylinder needs a positive radius and an axis")

    def distance(self, grid: IGrid) -> torch.Tensor:
        """Return the distance of each cell centre from the axis.

        Parameters
        ----------
        grid : IGrid
            Grid whose cell centres are measured.

        Returns
        -------
        Tensor
            Distances, shape ``(C,)``.
        """
        point = torch.tensor(self.point, dtype=grid.dtype, device=grid.device)
        axis = torch.tensor(self.axis, dtype=grid.dtype, device=grid.device)
        offset = grid.cell_centers - point
        along = offset @ (axis / axis.norm())
        return (offset - along[:, None] * axis / axis.norm()).norm(dim=1)

    @override
    def select(self, grid: IGrid) -> CellSelection:
        return CellSelection(grid, self.distance(grid) <= self.radius)


@dataclass(frozen=True)
class Summary:
    """Result of :func:`run`.

    Attributes
    ----------
    volume : float
        Volume of the selected cells.
    exact_volume : float
        ``pi r^2`` times the cavity depth.
    largest_distance : float
        Largest axis distance of a selected cell centre.
    mean_x : float
        Volume mean of the ``x`` coordinate over the selection.
    mean_speeds : tuple of float
        Mean speed inside the cylinder after each step.
    """

    volume: float
    exact_volume: float
    largest_distance: float
    mean_x: float
    mean_speeds: tuple[float, ...]


def cavity_config(
    output_dir: Path, *, resolution: int, steps: int
) -> GridfoamConfig:
    """Load the cavity case on a ``resolution`` square grid.

    Parameters
    ----------
    output_dir : Path
        Destination of the snapshots.
    resolution : int
        Cells along each side.
    steps : int
        Time steps to run, each written.

    Returns
    -------
    GridfoamConfig
        Validated CPU case.
    """
    data = yaml.safe_load(_CAVITY.read_text())
    data["fluxel"]["root_resolution"] = [resolution, resolution, 1]
    sim = data["simulator"]
    sim["device"] = "cpu"
    control = sim["control"]
    control["endTime"] = steps * control["deltaT"]
    control["writeInterval"] = 1
    control["output"]["output_dir"] = str(output_dir)
    sim["post_processing"] = {
        "regionStatistics": {
            "queries": {
                "core_speed": {
                    "field": "U",
                    "region": "core",
                    "magnitude": True,
                }
            }
        }
    }
    return GridfoamConfig.model_validate(data)


def selected_volume(
    region: CylinderRegion, output_dir: Path, *, resolution: int
) -> float:
    """Return the volume of the cavity cells ``region`` selects.

    Parameters
    ----------
    region : CylinderRegion
        Shape to select.
    output_dir : Path
        Output directory of the case; nothing is written.
    resolution : int
        Cells along each side.

    Returns
    -------
    float
        Sum of the selected cell volumes.
    """
    config = cavity_config(output_dir, resolution=resolution, steps=1)
    grid = CaseMesh.from_config(config).grid
    return float(region.select(grid).cell_volumes.sum())


def run(
    output_dir: Path,
    *,
    resolution: int = 16,
    steps: int = 3,
    radius: float = 0.02,
) -> Summary:
    """Select a cylinder in the cavity and average fields over it.

    Parameters
    ----------
    output_dir : Path
        Destination of the snapshots.
    resolution : int, optional
        Cells along each side.
    steps : int, optional
        Time steps to run.
    radius : float, optional
        Cylinder radius.

    Returns
    -------
    Summary
        Selected volume, geometric checks and the mean speeds.
    """
    region = CylinderRegion(_CENTRE, (0.0, 0.0, 1.0), radius)
    config = cavity_config(output_dir, resolution=resolution, steps=steps)
    runner = Runner(config, regions={"core": region})
    case = runner.prepare()
    grid = case.mesh.grid
    selection = region.select(grid)
    x_field = case.fields[PRESSURE].with_data(grid.cell_centers[:, 0])
    speeds = [
        float(state.regions["core_speed"]) for state in runner.iterate(case)
    ]
    return Summary(
        volume=float(selection.cell_volumes.sum()),
        exact_volume=math.pi * radius**2 * _DEPTH,
        largest_distance=float(region.distance(grid)[selection.indices].max()),
        mean_x=float(region_mean(x_field, selection)),
        mean_speeds=tuple(speeds),
    )


def main() -> None:
    """Run a 40 x 40 cavity for 20 steps and print the summary."""
    print(run(Path(__file__).parent / "outputs", resolution=40, steps=20))


if __name__ == "__main__":
    main()
