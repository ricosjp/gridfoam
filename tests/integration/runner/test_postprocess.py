"""Post-processing reports written by a run."""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path

import pytest

from gridfoam.meta.config import GridfoamConfig, PostProcessingConfig
from gridfoam.runner.runner import Runner

type CaseFactory = Callable[..., GridfoamConfig]

SOLVER_SUFFIXES = ("solver", "initial", "final", "iters", "converged")


def _with_reports(
    config: GridfoamConfig, reports: dict[str, object]
) -> GridfoamConfig:
    """Copy of ``config`` that writes the requested reports."""
    post = PostProcessingConfig.model_validate(reports)
    simulator = config.simulator.model_copy(update={"post_processing": post})
    return config.model_copy(update={"simulator": simulator})


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _columns(fields: list[str]) -> list[str]:
    return ["time"] + [
        f"{field}_{suffix}" for field in fields for suffix in SOLVER_SUFFIXES
    ]


class TestNumerics:
    """Report files hold one row per scheduled step."""

    @pytest.mark.parametrize(
        ("reports", "columns"),
        [
            pytest.param(
                {"solverInfo": {}},
                _columns(["Ux", "Uy", "Uz", "p"]),
                id="all-fields",
            ),
            pytest.param(
                {"solverInfo": {"fields": ["p"]}},
                _columns(["p"]),
                id="pressure-only",
            ),
        ],
    )
    def test_solver_info_writes_selected_columns_each_step(
        self,
        flow_case: CaseFactory,
        tmp_path: Path,
        reports: dict[str, object],
        columns: list[str],
    ) -> None:
        """Vector fields report one block of columns per component."""
        config = _with_reports(flow_case(end_time=2), reports)
        Runner.from_config(config).run()
        path = tmp_path / "out" / "solver_info.csv"
        with path.open(encoding="utf-8") as stream:
            assert next(csv.reader(stream)) == columns
        rows = _read(path)
        assert [float(row["time"]) for row in rows] == [1.0, 2.0]
        for row in rows:
            assert float(row["p_initial"]) >= float(row["p_final"])
            assert row["p_converged"] == "1"

    def test_continuity_error_rows_are_near_zero_each_step(
        self, flow_case: CaseFactory, tmp_path: Path
    ) -> None:
        config = _with_reports(flow_case(end_time=2), {"continuityError": {}})
        Runner.from_config(config).run()
        rows = _read(tmp_path / "out" / "continuity_error.csv")
        assert list(rows[0]) == ["time", "local", "global", "cumulative"]
        assert [float(row["time"]) for row in rows] == [1.0, 2.0]
        assert all(abs(float(row["local"])) < 1e-8 for row in rows)

    def test_write_interval_keeps_final_step(
        self, flow_case: CaseFactory, tmp_path: Path
    ) -> None:
        """Every second step is written, and the last step always is."""
        config = _with_reports(
            flow_case(end_time=3), {"solverInfo": {"writeInterval": 2}}
        )
        Runner.from_config(config).run()
        rows = _read(tmp_path / "out" / "solver_info.csv")
        assert [float(row["time"]) for row in rows] == [2.0, 3.0]

    def test_final_state_carries_continuity_error(
        self, flow_case: CaseFactory
    ) -> None:
        """The final ``RunState`` carries the continuity diagnostic."""
        config = _with_reports(flow_case(), {"continuityError": {}})
        state = Runner.from_config(config).run()
        assert state.continuity is not None
        assert abs(state.continuity.local) < 1e-8


class TestErrorHandling:
    """Reports that cannot be built are rejected before the first step."""

    def test_unknown_solver_info_field_is_rejected_before_writing(
        self, flow_case: CaseFactory, tmp_path: Path
    ) -> None:
        config = _with_reports(flow_case(), {"solverInfo": {"fields": ["T"]}})
        with pytest.raises(ValueError, match="unknown field"):
            Runner.from_config(config).run()
        assert not (tmp_path / "out" / "solver_info.csv").exists()
