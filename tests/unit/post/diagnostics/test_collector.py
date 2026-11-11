"""Per-step continuity and solver CSV reports."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch
from tests.helpers.grids import make_grid

from gridfoam.algorithm.result import SolveRecord
from gridfoam.core.fields import FaceField
from gridfoam.linalg.performance import ScalarPerformance, SolverPerformance
from gridfoam.meta.config import (
    ContinuityErrorConfig,
    OutputConfig,
    PostProcessingConfig,
    SolverInfoConfig,
)
from gridfoam.meta.enums import BoundaryKind
from gridfoam.meta.field_names import PRESSURE, VELOCITY
from gridfoam.post.diagnostics import (
    ContinuityError,
    DiagnosticsCollector,
    aggregate_performances,
)
from gridfoam.utils.dimensions import dimVolumetricFlux

COMPONENTS = {PRESSURE: 1, VELOCITY: 3}


@pytest.fixture
def output(tmp_path: Path) -> OutputConfig:
    return OutputConfig(output_dir=tmp_path / "out", base_name="case")


def _read(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.reader(stream))


def _scalar(
    solver: str = "PCG",
    initial: float = 1.0,
    final: float = 1e-4,
    iterations: int = 3,
    *,
    converged: bool = True,
) -> SolverPerformance:
    return SolverPerformance.from_scalar(
        solver, ScalarPerformance(initial, final, iterations, converged)
    )


def _source_flux(value: float = 0.1) -> FaceField:
    grid = make_grid()
    size = grid.boundary_side_size(BoundaryKind.DOMAIN)
    return FaceField.from_faces(
        grid,
        dimVolumetricFlux,
        domain=torch.full((size,), value, dtype=grid.dtype),
    )


def _step(
    collector: DiagnosticsCollector,
    step: int,
    *,
    phi: FaceField | None = None,
    records: list[SolveRecord] | None = None,
    final: bool = False,
) -> None:
    collector.record_step(
        step,
        time=float(step),
        delta_t=1.0,
        phi=phi,
        performances=[] if records is None else records,
        final=final,
    )


class TestAggregatePerformances:
    """Repeated solves of one field collapse into a single record."""

    def test_empty_records(self) -> None:
        assert aggregate_performances([]) == {}

    def test_first_initial_last_final_and_summed_iterations(self) -> None:
        records = [
            SolveRecord(
                PRESSURE, _scalar(initial=1.0, final=0.1, iterations=4)
            ),
            SolveRecord(
                PRESSURE, _scalar(initial=0.2, final=1e-3, iterations=6)
            ),
        ]
        merged = aggregate_performances(records)[PRESSURE]
        (component,) = merged.components
        assert component.initial_residual == 1.0
        assert component.final_residual == 1e-3
        assert component.n_iterations == 10

    @pytest.mark.parametrize(
        ("first", "second", "expected"),
        [
            (True, True, True),
            (True, False, False),
            (False, True, False),
        ],
    )
    def test_converged_only_if_every_solve_converged(
        self, first: bool, second: bool, expected: bool
    ) -> None:
        records = [
            SolveRecord(PRESSURE, _scalar(converged=first)),
            SolveRecord(PRESSURE, _scalar(converged=second)),
        ]
        assert aggregate_performances(records)[PRESSURE].converged is expected

    def test_last_solver_name_is_kept(self) -> None:
        records = [
            SolveRecord(PRESSURE, _scalar("PCG")),
            SolveRecord(PRESSURE, _scalar("GAMG")),
        ]
        assert aggregate_performances(records)[PRESSURE].solver == "GAMG"

    def test_singular_flag_is_sticky(self) -> None:
        singular = SolverPerformance.from_scalar(
            "PCG", ScalarPerformance(1.0, 1.0, 1, False, True)
        )
        records = [
            SolveRecord(PRESSURE, singular),
            SolveRecord(PRESSURE, _scalar()),
        ]
        (component,) = aggregate_performances(records)[PRESSURE].components
        assert component.singular

    def test_fields_stay_separate_and_components_merge_elementwise(
        self,
    ) -> None:
        vector = SolverPerformance(
            "PBiCGStab",
            (ScalarPerformance(1.0, 0.1, 1), ScalarPerformance(2.0, 0.2, 2)),
        )
        later = SolverPerformance(
            "PBiCGStab",
            (ScalarPerformance(0.5, 0.01, 3), ScalarPerformance(0.6, 0.02, 4)),
        )
        merged = aggregate_performances(
            [
                SolveRecord(VELOCITY, vector),
                SolveRecord(PRESSURE, _scalar()),
                SolveRecord(VELOCITY, later),
            ]
        )
        assert set(merged) == {PRESSURE, VELOCITY}
        first, second = merged[VELOCITY].components
        assert (first.initial_residual, first.final_residual) == (1.0, 0.01)
        assert (second.initial_residual, second.final_residual) == (2.0, 0.02)
        assert (first.n_iterations, second.n_iterations) == (4, 6)

    def test_component_count_change_is_rejected(self) -> None:
        records = [
            SolveRecord(VELOCITY, _scalar()),
            SolveRecord(
                VELOCITY,
                SolverPerformance.combine(
                    "PBiCGStab", [ScalarPerformance(1.0, 0.1)] * 2
                ),
            ),
        ]
        with pytest.raises(ValueError, match="component count changed"):
            aggregate_performances(records)


class TestErrorHandling:
    """Invalid configuration and call order are rejected."""

    def test_unknown_solver_info_field(self, output: OutputConfig) -> None:
        config = PostProcessingConfig(solverInfo=SolverInfoConfig(fields=["T"]))
        with pytest.raises(ValueError, match="unknown field"):
            DiagnosticsCollector(config, output, COMPONENTS)

    @pytest.mark.parametrize("repeat", [1, 0], ids=["repeat", "regress"])
    def test_steps_must_increase(
        self, output: OutputConfig, repeat: int
    ) -> None:
        collector = DiagnosticsCollector(
            PostProcessingConfig(), output, COMPONENTS
        )
        _step(collector, 2)
        with pytest.raises(ValueError, match="increase strictly"):
            _step(collector, 2 - repeat)

    def test_continuity_needs_a_flux(self, output: OutputConfig) -> None:
        config = PostProcessingConfig(continuityError=ContinuityErrorConfig())
        collector = DiagnosticsCollector(config, output, COMPONENTS)
        with pytest.raises(ValueError, match="requires a flow flux"):
            _step(collector, 1, phi=None)

    def test_component_count_change_between_steps(
        self, output: OutputConfig
    ) -> None:
        config = PostProcessingConfig(solverInfo=SolverInfoConfig(fields=["U"]))
        collector = DiagnosticsCollector(config, output, COMPONENTS)
        with pytest.raises(ValueError, match="component count changed"):
            _step(collector, 1, records=[SolveRecord(VELOCITY, _scalar())])

    def test_existing_reports_are_protected(self, tmp_path: Path) -> None:
        output = OutputConfig(
            output_dir=tmp_path, base_name="case", overwrite_file=False
        )
        (tmp_path / "continuity_error.csv").write_text("old")
        config = PostProcessingConfig(continuityError=ContinuityErrorConfig())
        with pytest.raises(FileExistsError):
            DiagnosticsCollector(config, output, COMPONENTS)


class TestContinuityReport:
    """Continuity rows follow the interval and track the running sum."""

    def test_header_and_interval_rows(self, output: OutputConfig) -> None:
        config = PostProcessingConfig(
            continuityError=ContinuityErrorConfig(writeInterval=2)
        )
        collector = DiagnosticsCollector(config, output, COMPONENTS)
        for step in range(1, 5):
            _step(collector, step, phi=_source_flux())
        rows = _read(output.output_dir / "continuity_error.csv")
        assert rows[0] == ["time", "local", "global", "cumulative"]
        assert [row[0] for row in rows[1:]] == ["2.0", "4.0"]

    def test_final_step_is_written_off_interval(
        self, output: OutputConfig
    ) -> None:
        config = PostProcessingConfig(
            continuityError=ContinuityErrorConfig(writeInterval=10)
        )
        collector = DiagnosticsCollector(config, output, COMPONENTS)
        _step(collector, 1, phi=_source_flux())
        _step(collector, 2, phi=_source_flux(), final=True)
        rows = _read(output.output_dir / "continuity_error.csv")
        assert [row[0] for row in rows[1:]] == ["2.0"]

    def test_cumulative_error_includes_unwritten_steps(
        self, output: OutputConfig
    ) -> None:
        config = PostProcessingConfig(
            continuityError=ContinuityErrorConfig(writeInterval=3)
        )
        collector = DiagnosticsCollector(config, output, COMPONENTS)
        for step in range(1, 4):
            _step(collector, step, phi=_source_flux())
        last = collector.last_continuity
        assert isinstance(last, ContinuityError)
        assert last.cumulative == pytest.approx(3 * last.global_error)
        row = _read(output.output_dir / "continuity_error.csv")[1]
        assert float(row[3]) == pytest.approx(last.cumulative)
        assert float(row[2]) == pytest.approx(last.global_error)

    def test_balanced_flux_has_zero_error(self, output: OutputConfig) -> None:
        config = PostProcessingConfig(continuityError=ContinuityErrorConfig())
        collector = DiagnosticsCollector(config, output, COMPONENTS)
        _step(collector, 1, phi=_source_flux(0.0))
        assert collector.last_continuity == ContinuityError(0.0, 0.0, 0.0)

    def test_last_continuity_is_none_when_disabled(
        self, output: OutputConfig
    ) -> None:
        collector = DiagnosticsCollector(
            PostProcessingConfig(), output, COMPONENTS
        )
        _step(collector, 1)
        assert collector.last_continuity is None


class TestSolverInfoReport:
    """Solver rows list one block of columns per configured component."""

    def test_scalar_row(self, output: OutputConfig) -> None:
        config = PostProcessingConfig(solverInfo=SolverInfoConfig(fields=["p"]))
        collector = DiagnosticsCollector(config, output, COMPONENTS)
        _step(collector, 1, records=[SolveRecord(PRESSURE, _scalar())])
        header, row = _read(output.output_dir / "solver_info.csv")
        assert header == [
            "time",
            "p_solver",
            "p_initial",
            "p_final",
            "p_iters",
            "p_converged",
        ]
        assert row[0] == "1.0"
        assert row[1] == "PCG"
        assert float(row[2]) == 1.0
        assert float(row[3]) == 1e-4
        assert row[4:] == ["3", "1"]

    def test_vector_components_share_the_field_flag(
        self, output: OutputConfig
    ) -> None:
        config = PostProcessingConfig(solverInfo=SolverInfoConfig(fields=["U"]))
        performance = SolverPerformance(
            "PBiCGStab",
            (
                ScalarPerformance(1.0, 1e-3, 2, True),
                ScalarPerformance(0.5, 2e-3, 3, True),
                ScalarPerformance(0.2, 3e-3, 4, False),
            ),
        )
        collector = DiagnosticsCollector(config, output, COMPONENTS)
        _step(collector, 1, records=[SolveRecord(VELOCITY, performance)])
        header, row = _read(output.output_dir / "solver_info.csv")
        assert header[1::5] == ["Ux_solver", "Uy_solver", "Uz_solver"]
        assert row[4::5] == ["2", "3", "4"]
        assert row[5::5] == ["0", "0", "0"]

    def test_all_fields_are_reported_when_unspecified(
        self, output: OutputConfig
    ) -> None:
        config = PostProcessingConfig(solverInfo=SolverInfoConfig())
        DiagnosticsCollector(config, output, COMPONENTS)
        header = _read(output.output_dir / "solver_info.csv")[0]
        assert header[1::5] == [
            "p_solver",
            "Ux_solver",
            "Uy_solver",
            "Uz_solver",
        ]

    def test_repeated_field_names_are_collapsed(
        self, output: OutputConfig
    ) -> None:
        config = PostProcessingConfig(
            solverInfo=SolverInfoConfig(fields=["p", "p"])
        )
        DiagnosticsCollector(config, output, COMPONENTS)
        header = _read(output.output_dir / "solver_info.csv")[0]
        assert header.count("p_solver") == 1

    def test_absent_solve_leaves_empty_cells(
        self, output: OutputConfig
    ) -> None:
        config = PostProcessingConfig(solverInfo=SolverInfoConfig())
        collector = DiagnosticsCollector(config, output, COMPONENTS)
        _step(collector, 1, records=[SolveRecord(PRESSURE, _scalar())])
        row = _read(output.output_dir / "solver_info.csv")[1]
        assert row[1] == "PCG"
        assert row[6:] == [""] * 15

    def test_repeated_solves_are_aggregated_into_one_row(
        self, output: OutputConfig
    ) -> None:
        config = PostProcessingConfig(solverInfo=SolverInfoConfig(fields=["p"]))
        collector = DiagnosticsCollector(config, output, COMPONENTS)
        records = [
            SolveRecord(PRESSURE, _scalar(iterations=2)),
            SolveRecord(PRESSURE, _scalar(iterations=5)),
        ]
        _step(collector, 1, records=records)
        rows = _read(output.output_dir / "solver_info.csv")
        assert len(rows) == 2
        assert rows[1][4] == "7"

    def test_interval_and_final_flag_select_rows(
        self, output: OutputConfig
    ) -> None:
        config = PostProcessingConfig(
            solverInfo=SolverInfoConfig(fields=["p"], writeInterval=2)
        )
        collector = DiagnosticsCollector(config, output, COMPONENTS)
        records = [SolveRecord(PRESSURE, _scalar())]
        for step in range(1, 4):
            _step(collector, step, records=records, final=step == 3)
        rows = _read(output.output_dir / "solver_info.csv")
        assert [row[0] for row in rows[1:]] == ["2.0", "3.0"]


class TestNoReports:
    """Without configured reports no files are created."""

    def test_empty_configuration_writes_nothing(
        self, output: OutputConfig
    ) -> None:
        collector = DiagnosticsCollector(
            PostProcessingConfig(), output, COMPONENTS
        )
        _step(collector, 1)
        assert not (output.output_dir / "continuity_error.csv").exists()
        assert not (output.output_dir / "solver_info.csv").exists()
