"""Record a field at probe points on every written step.

Interface
    ``ISnapshotWriter`` (runner layer): ``start`` before the first step,
    ``write`` for each written ``RunState`` and ``finish`` after the loop.
Where it plugs in
    ``Runner(config, writer=ProbeWriter(...))``. ``Runner.iterate`` calls
    the writer on the steps the ``writeInterval`` schedule selects. The
    probe writer wraps another writer, by default the built-in
    ``SnapshotWriter``, so the VTK output is kept.
What it computes
    The lid-driven cavity with the velocity of the cells nearest two
    points written to ``probes_U.csv``, one row per written step.

Run from the repository root::

    uv run python -m examples.extending.snapshot_writer.run
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import final, override

import torch
import yaml
from torch import Tensor

from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.config.base import Float3
from gridfoam.meta.field_names import FieldName, field_name
from gridfoam.post.csv_series import CsvSeries
from gridfoam.runner import (
    ICase,
    ISnapshotWriter,
    Runner,
    RunState,
    SnapshotWriter,
)

_CAVITY = Path(__file__).parents[2] / "cavity" / "gridfoam" / "case.yaml"
#: Cavity centre and a point just below the moving lid.
PROBES: tuple[Float3, ...] = ((0.05, 0.05, 0.005), (0.05, 0.09, 0.005))


def nearest_cells(grid: IGrid, points: Sequence[Float3]) -> Tensor:
    """Return the cell whose centre is closest to each point.

    Parameters
    ----------
    grid : IGrid
        Grid searched.
    points : sequence of Float3
        Probe locations.

    Returns
    -------
    Tensor
        Cell index of each point, shape ``(P,)``.
    """
    target = torch.tensor(points, dtype=grid.dtype, device=grid.device)
    return torch.cdist(target, grid.cell_centers).argmin(1)


@final
class ProbeWriter(ISnapshotWriter):
    """Append a field at fixed points to a CSV file, then call ``inner``.

    The nearest cells are found again after a remesh.

    Parameters
    ----------
    points : sequence of Float3
        Probe locations.
    name : str
        Probed cell field.
    inner : ISnapshotWriter, optional
        Writer that also receives every call, the VTK writer by default.
    """

    def __init__(
        self,
        points: Sequence[Float3],
        name: str,
        inner: ISnapshotWriter | None = None,
    ) -> None:
        self.points = tuple(points)
        self.name: FieldName = field_name(name)
        self.inner = SnapshotWriter() if inner is None else inner
        self._series: CsvSeries | None = None
        self._cells = torch.empty(0, dtype=torch.long)
        self._grid_id = -1

    @property
    def path(self) -> Path | None:
        """CSV file of the current series, set by :meth:`start`."""
        return None if self._series is None else self._series.path

    @override
    def start(self, case: ICase) -> None:
        output = case.config.simulator.control.output
        size = case.fields[self.name].data[0].numel()
        header = ["time"] + [
            f"{self.name}_{point}_{component}"
            for point in range(len(self.points))
            for component in range(size)
        ]
        self._series = CsvSeries(
            output.output_dir / f"probes_{self.name}.csv", header
        )
        self.inner.start(case)

    @override
    def write(self, case: ICase, state: RunState) -> None:
        assert self._series is not None, "start was not called"
        if case.mesh.grid_id != self._grid_id:
            self._cells = nearest_cells(case.mesh.grid, self.points)
            self._grid_id = case.mesh.grid_id
        values = state.fields[self.name].data[self._cells].reshape(-1)
        self._series.append([state.time, *values.tolist()])
        self.inner.write(case, state)

    @override
    def finish(self, case: ICase) -> None:
        self.inner.finish(case)


@dataclass(frozen=True, eq=False)
class Summary:
    """Result of :func:`run`.

    Attributes
    ----------
    csv : Path
        Probe file.
    states : tuple of RunState
        Every completed step, each one written.
    """

    csv: Path
    states: tuple[RunState, ...] = field(repr=False)


def cavity_config(
    output_dir: Path, *, resolution: int, steps: int
) -> GridfoamConfig:
    """Load the cavity case on a ``resolution`` square grid.

    Parameters
    ----------
    output_dir : Path
        Destination of the snapshots and the probe file.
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
    return GridfoamConfig.model_validate(data)


def run(output_dir: Path, *, resolution: int = 8, steps: int = 3) -> Summary:
    """Run the cavity with velocity probes.

    Parameters
    ----------
    output_dir : Path
        Destination of the snapshots and ``probes_U.csv``.
    resolution : int, optional
        Cells along each side.
    steps : int, optional
        Time steps, each written.

    Returns
    -------
    Summary
        Probe file and the completed steps.
    """
    config = cavity_config(output_dir, resolution=resolution, steps=steps)
    writer = ProbeWriter(PROBES, "U")
    states = tuple(Runner(config, writer=writer).iterate())
    assert writer.path is not None
    return Summary(writer.path, states)


def main() -> None:
    """Run a 20 x 20 cavity for 40 steps and print the probe file."""
    summary = run(Path(__file__).parent / "outputs", resolution=20, steps=40)
    print(summary.csv.read_text())


if __name__ == "__main__":
    main()
