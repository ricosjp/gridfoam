"""The probe writer records one CSV row per written cavity step."""

from __future__ import annotations

import csv
from pathlib import Path

import torch
from examples.extending.snapshot_writer.run import PROBES, run


class TestNumerics:
    def test_rows_hold_the_probed_velocity_of_each_step(
        self, tmp_path: Path
    ) -> None:
        summary = run(tmp_path, resolution=8, steps=3)
        with summary.csv.open(newline="", encoding="utf-8") as stream:
            header, *rows = list(csv.reader(stream))
        assert header[0] == "time"
        assert len(header) == 1 + 3 * len(PROBES)
        assert len(rows) == len(summary.states) == 3
        grid = summary.states[0].velocity.grid
        target = torch.tensor(PROBES, dtype=grid.dtype)
        cells = torch.cdist(target, grid.cell_centers).argmin(1)
        for row, state in zip(rows, summary.states, strict=True):
            assert float(row[0]) == state.time
            expected = state.velocity.data[cells].reshape(-1)
            torch.testing.assert_close(
                torch.tensor(
                    [float(value) for value in row[1:]], dtype=expected.dtype
                ),
                expected,
                rtol=0.0,
                atol=0.0,
            )
        # The moving lid drags the fluid below it along +x.
        lid_ux = float(rows[-1][1 + 3])
        assert lid_ux > abs(float(rows[-1][1]))
        # The wrapped VTK writer still ran.
        assert (tmp_path / "cavity_cells.pvd").is_file()
