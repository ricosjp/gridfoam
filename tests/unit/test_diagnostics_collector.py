"""Diagnostics CSV rows follow the collector's interval and column names.

Continuity and solver files are written when the step is on the
configured interval or the caller marks it final. Vector columns use
``Ux``, ``Uy`` and ``Uz``. The converged flag is the field-level flag,
repeated for every component. An empty post-processing configuration
writes no files.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from tests.helpers import make_grid

from gridfoam.algorithm.result import SolveRecord
from gridfoam.core.fields import FaceField
from gridfoam.linalg.performance import ScalarPerformance, SolverPerformance
from gridfoam.meta.config import (
    ContinuityErrorConfig,
    OutputConfig,
    PostProcessingConfig,
    SolverInfoConfig,
)
from gridfoam.meta.field_names import field_name
from gridfoam.post.diagnostics import DiagnosticsCollector
from gridfoam.utils.dimensions import dimVolumetricFlux


@pytest.fixture
def diagnostics_output(tmp_path: Path) -> OutputConfig:
    """Output directory used by one diagnostics test.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory.

    Returns
    -------
    OutputConfig
        Configuration that writes into ``tmp_path``.
    """
    return OutputConfig(output_dir=tmp_path / "out", base_name="diagnostics")


def _zero_flux() -> FaceField:
    """Scalar flux that is zero on every face.

    Returns
    -------
    FaceField
        Zero volumetric flux on a tiny grid.
    """
    return FaceField.zeros(make_grid((4, 4, 1)), dimVolumetricFlux)


def test_collector_writes_continuity_rows_on_interval(
    diagnostics_output: OutputConfig,
) -> None:
    """Interval rows and a final off-interval step are written."""
    config = PostProcessingConfig(
        continuityError=ContinuityErrorConfig(writeInterval=2),
    )
    collector = DiagnosticsCollector(
        config,
        diagnostics_output,
        {field_name("p"): 1},
    )
    phi = _zero_flux()
    for step in range(1, 6):
        collector.record_step(
            step,
            time=float(step),
            delta_t=1.0,
            phi=phi,
            performances=[],
            final=step == 5,
        )

    csv_path = diagnostics_output.output_dir / "continuity_error.csv"
    with csv_path.open(encoding="utf-8") as handle:
        rows = list(csv.reader(handle))

    assert rows[0] == ["time", "local", "global", "cumulative"]
    assert [row[0] for row in rows[1:]] == ["2.0", "4.0", "5.0"]


def test_collector_writes_solver_info_immediately(
    diagnostics_output: OutputConfig,
) -> None:
    """A solver row is on disk after ``record_step`` and is not repeated."""
    config = PostProcessingConfig(
        solverInfo=SolverInfoConfig(fields=["p"], writeInterval=1),
    )
    performance = SolverPerformance.from_scalar(
        "PCG",
        ScalarPerformance(1.0, 1e-4, 3, True),
    )
    collector = DiagnosticsCollector(
        config,
        diagnostics_output,
        {field_name("p"): 1},
    )
    collector.record_step(
        1,
        time=0.5,
        delta_t=0.5,
        phi=_zero_flux(),
        performances=[SolveRecord(field_name("p"), performance)],
    )

    csv_path = diagnostics_output.output_dir / "solver_info.csv"
    with csv_path.open(encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == [
        "time",
        "p_solver",
        "p_initial",
        "p_final",
        "p_iters",
        "p_converged",
    ]
    assert rows[1][0] == "0.5"
    assert rows[1][1] == "PCG"
    assert rows[1][4] == "3"
    assert rows[1][5] == "1"

    with csv_path.open(encoding="utf-8") as handle:
        assert len(list(csv.reader(handle))) == 2


def test_collector_writes_vector_columns_per_component(
    diagnostics_output: OutputConfig,
) -> None:
    """Vector columns keep each component residual and share one flag."""
    config = PostProcessingConfig(
        solverInfo=SolverInfoConfig(fields=["U"], writeInterval=1),
    )
    performance = SolverPerformance(
        "PBiCGStab",
        (
            ScalarPerformance(1.0, 1e-3, 2, True),
            ScalarPerformance(0.5, 2e-3, 3, True),
            ScalarPerformance(0.2, 3e-3, 4, False),
        ),
    )
    collector = DiagnosticsCollector(
        config,
        diagnostics_output,
        {field_name("U"): 3},
    )
    collector.record_step(
        1,
        time=1.0,
        delta_t=1.0,
        phi=_zero_flux(),
        performances=[SolveRecord(field_name("U"), performance)],
    )

    csv_path = diagnostics_output.output_dir / "solver_info.csv"
    with csv_path.open(encoding="utf-8") as handle:
        rows = list(csv.reader(handle))

    assert rows[0] == [
        "time",
        "Ux_solver",
        "Ux_initial",
        "Ux_final",
        "Ux_iters",
        "Ux_converged",
        "Uy_solver",
        "Uy_initial",
        "Uy_final",
        "Uy_iters",
        "Uy_converged",
        "Uz_solver",
        "Uz_initial",
        "Uz_final",
        "Uz_iters",
        "Uz_converged",
    ]
    assert rows[1][4] == "2"
    assert rows[1][9] == "3"
    assert rows[1][14] == "4"
    assert rows[1][5] == rows[1][10] == rows[1][15] == "0"


def test_empty_post_processing_writes_no_files(
    diagnostics_output: OutputConfig,
) -> None:
    """Continuity and solver writers stay absent when neither is configured."""
    collector = DiagnosticsCollector(
        PostProcessingConfig(),
        diagnostics_output,
        {field_name("p"): 1},
    )
    collector.record_step(
        1,
        time=1.0,
        delta_t=1.0,
        phi=None,
        performances=[],
    )
    assert not (diagnostics_output.output_dir / "continuity_error.csv").exists()
    assert not (diagnostics_output.output_dir / "solver_info.csv").exists()
