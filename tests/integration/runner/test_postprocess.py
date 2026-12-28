"""Post-processing reports written by a run."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from tests.helpers.cases import build_flow_case, channel_force_coeff
from tests.helpers.grids import write_immersed_plane

from gridfoam.meta.config import GridfoamConfig, PostProcessingConfig
from gridfoam.runner.runner import Runner
from gridfoam.runner.simulation import Simulation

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
        tmp_path: Path,
        reports: dict[str, object],
        columns: list[str],
    ) -> None:
        """Vector fields report one block of columns per component."""
        config = _with_reports(build_flow_case(tmp_path, end_time=2), reports)
        Runner.from_config(config).run()
        path = tmp_path / "out" / "solver_info.csv"
        with path.open(encoding="utf-8") as stream:
            assert next(csv.reader(stream)) == columns
        rows = _read(path)
        assert [float(row["time"]) for row in rows] == [1.0, 2.0]
        for row in rows:
            assert float(row["p_initial"]) >= float(row["p_final"])
            assert row["p_converged"] == "1"
        assert not (path.parent / "region_residuals.csv").exists()

    def test_region_rows_follow_the_grid_and_each_pressure_solve(
        self, tmp_path: Path
    ) -> None:
        """Slide a wall to open a gap, then close it again."""
        config = build_flow_case(
            tmp_path,
            algorithm="PISO",
            n_correctors=2,
            end_time=3,
            motion="dynamic",
            resolution=(8, 4, 1),
            upper=(1.0, 0.4, 0.1),
            mesh_path=write_immersed_plane(tmp_path, 8, 0.3),
        )
        data = config.model_dump(by_alias=True)
        conditions = data["simulator"]["conditions"]
        for field in ("U", "p"):
            conditions[field]["boundary"]["outlet"]["patches"].append(
                "_default"
            )
        conditions["U"]["internal"] = [0.6, 0.0, 0.0]
        data["simulator"]["post_processing"] = {
            "solverInfo": {"fields": ["p"], "regionResiduals": True}
        }
        runner = Runner.from_config(GridfoamConfig.model_validate(data))

        def slide(case: Simulation, index: int, time: float) -> None:
            if index > 1:
                case.remesh(translation=(0.0, 0.58 if index == 2 else 0.0, 0.0))

        steps = list(runner.iterate(before_step=slide))
        assert [step.grid_id for step in steps] == [0, 1, 2]
        rows = _read(tmp_path / "out" / "region_residuals.csv")
        assert len(rows) == 10
        for step, count in zip(steps, (2, 1, 2), strict=True):
            assert [r.name for r in step.records] == ["U", "p", "p"]
            for solve_id in (1, 2):
                performance = step.records[solve_id].performance
                regions = performance.components[0].regions
                assert [r.region_id for r in regions] == list(range(count))
                assert (
                    max(r.final_residual for r in regions)
                    == performance.final_residual
                )
                for region in regions:
                    row = rows.pop(0)
                    assert row == {
                        "step": str(step.index),
                        "time": str(step.time),
                        "grid_id": str(step.grid_id),
                        "solve_id": str(solve_id),
                        "field": "p",
                        "region_id": str(region.region_id),
                        "initial": str(region.initial_residual),
                        "final": str(region.final_residual),
                        "converged": str(int(region.converged)),
                    }
        assert len(_read(tmp_path / "out" / "solver_info.csv")) == 3

    @pytest.mark.parametrize("field", ["p", "U"])
    def test_region_rows_follow_solver_info_selection(
        self, tmp_path: Path, field: str
    ) -> None:
        config = _with_reports(
            build_flow_case(tmp_path, end_time=3),
            {
                "solverInfo": {
                    "fields": [field],
                    "writeInterval": 2,
                    "regionResiduals": True,
                }
            },
        )
        Runner.from_config(config).run()
        rows = _read(tmp_path / "out" / "region_residuals.csv")
        assert [row["step"] for row in rows] == (
            ["2", "3"] if field == "p" else []
        )
        assert all(row["region_id"] == "0" for row in rows)

    def test_continuity_error_rows_are_near_zero_each_step(
        self, tmp_path: Path
    ) -> None:
        config = _with_reports(
            build_flow_case(tmp_path, end_time=2), {"continuityError": {}}
        )
        Runner.from_config(config).run()
        rows = _read(tmp_path / "out" / "continuity_error.csv")
        assert list(rows[0]) == ["time", "local", "global", "cumulative"]
        assert [float(row["time"]) for row in rows] == [1.0, 2.0]
        assert all(abs(float(row["local"])) < 1e-8 for row in rows)

    def test_write_interval_keeps_final_step(self, tmp_path: Path) -> None:
        """Every second step is written, and the last step always is."""
        config = _with_reports(
            build_flow_case(tmp_path, end_time=3),
            {"solverInfo": {"writeInterval": 2}},
        )
        Runner.from_config(config).run()
        rows = _read(tmp_path / "out" / "solver_info.csv")
        assert [float(row["time"]) for row in rows] == [2.0, 3.0]

    def test_final_state_carries_continuity_error(self, tmp_path: Path) -> None:
        """The final ``StepResult`` carries the continuity diagnostic."""
        config = _with_reports(
            build_flow_case(tmp_path), {"continuityError": {}}
        )
        state = Runner.from_config(config).run()
        assert state.continuity is not None
        assert abs(state.continuity.local) < 1e-8

    def test_force_report_includes_scheduled_and_final_steps(
        self, tmp_path: Path
    ) -> None:
        config = _with_reports(
            build_flow_case(tmp_path, end_time=3, walls="noSlip"),
            {"forceCoeff": channel_force_coeff(write_interval=2)},
        )
        state = Runner.from_config(config).run()
        rows = _read(tmp_path / "out" / "coefficients.csv")
        assert [float(row["time"]) for row in rows] == [2.0, 3.0]
        assert state.forces is not None
        drag = float(state.forces.coefficients.Cd)
        assert drag > 0
        assert float(rows[-1]["Cd"]) == pytest.approx(drag)


class TestErrorHandling:
    """Reports that cannot be built are rejected before the first step."""

    def test_region_report_respects_overwrite(self, tmp_path: Path) -> None:
        config = _with_reports(
            build_flow_case(tmp_path, overwrite=False),
            {"solverInfo": {"regionResiduals": True}},
        )
        report = tmp_path / "out" / "region_residuals.csv"
        report.parent.mkdir(exist_ok=True)
        report.write_text("keep")
        with pytest.raises(FileExistsError, match="output already exists"):
            Runner.from_config(config)
        assert report.read_text() == "keep"

    def test_unknown_solver_info_field_is_rejected_before_writing(
        self, tmp_path: Path
    ) -> None:
        config = _with_reports(
            build_flow_case(tmp_path), {"solverInfo": {"fields": ["T"]}}
        )
        with pytest.raises(ValueError, match="unknown field"):
            Runner.from_config(config).run()
        assert not (tmp_path / "out" / "solver_info.csv").exists()
