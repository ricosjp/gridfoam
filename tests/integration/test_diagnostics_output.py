"""``DiagnosticsCollector.record_step`` appends one CSV row per call."""

from __future__ import annotations

from pathlib import Path

from tests.helpers import make_grid

from gridfoam.algorithm.result import SolveRecord
from gridfoam.core.fields import FaceField
from gridfoam.linalg.performance import ScalarPerformance, SolverPerformance
from gridfoam.meta.config import OutputConfig, PostProcessingConfig
from gridfoam.meta.field_names import PHI, PRESSURE, VELOCITY
from gridfoam.post.diagnostics import DiagnosticsCollector
from gridfoam.utils.dimensions import dimVolumetricFlux


def test_record_step_appends_a_csv_row(tmp_path: Path) -> None:
    """A continuity report gains one data row when a step is recorded.

    The collector writes the header when it is constructed. ``record_step``
    appends the step. The same call also appends a solver-info row.
    """
    grid = make_grid((4, 4, 1))
    phi = FaceField.zeros(grid, dimVolumetricFlux, name=PHI)
    output = OutputConfig(
        output_dir=tmp_path, base_name="diagnostics", overwrite_file=True
    )
    collector = DiagnosticsCollector(
        PostProcessingConfig.model_validate(
            {
                "continuityError": {},
                "solverInfo": {"fields": ["p"]},
            }
        ),
        output,
        {VELOCITY: 3, PRESSURE: 1},
    )
    continuity = tmp_path / "continuity_error.csv"
    solvers = tmp_path / "solver_info.csv"
    before = continuity.read_text().splitlines()
    assert before == ["time,local,global,cumulative"]

    collector.record_step(
        1,
        time=1.0,
        delta_t=1.0,
        phi=phi,
        performances=[
            SolveRecord(
                PRESSURE,
                SolverPerformance.from_scalar(
                    "PCG",
                    ScalarPerformance(
                        initial_residual=0.2,
                        final_residual=1.0e-8,
                        n_iterations=3,
                        converged=True,
                    ),
                ),
            )
        ],
        final=True,
    )

    rows = continuity.read_text().splitlines()
    assert len(rows) == len(before) + 1
    assert rows[1].split(",")[0] == "1.0"
    solver_rows = solvers.read_text().splitlines()
    assert len(solver_rows) == 2
    assert solver_rows[0].startswith("time,")
    assert "p_solver" in solver_rows[0]
