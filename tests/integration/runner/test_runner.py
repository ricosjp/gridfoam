"""Runner: the stop rule of a run and protection of its own output.

The overwrite rule itself is unit-tested in ``unit/runner/test_loader.py``;
here a real run checks that the files it writes are the ones detected.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from tests.helpers.cases import build_flow_case

from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import PRESSURE, VELOCITY
from gridfoam.runner.runner import Runner


class TestNumerics:
    """The final state follows the algorithm's stop rule."""

    @pytest.mark.parametrize("algorithm", ["SIMPLE", "PISO", "PIMPLE"])
    def test_disabling_momentum_predictor_keeps_pressure_solves(
        self, tmp_path: Path, algorithm: str
    ) -> None:
        config = build_flow_case(tmp_path, algorithm=algorithm)
        data = config.model_dump(by_alias=True)
        data["simulator"]["fvSolution"][algorithm]["momentumPredictor"] = False
        state = Runner.from_config(GridfoamConfig.model_validate(data)).run()
        assert {record.name for record in state.records} == {PRESSURE}

    @pytest.mark.parametrize(
        ("options", "last_index", "last_time", "last_delta_t"),
        [
            pytest.param(
                {"end_time": 3},
                3,
                3.0,
                1.0,
                id="simple-all-iterations",
            ),
            pytest.param(
                {"end_time": 3, "residual": {"p": 1e20}},
                1,
                1.0,
                1.0,
                id="simple-stops-on-convergence",
            ),
            pytest.param(
                {"algorithm": "PISO", "end_time": 0.3, "delta_t": 0.1},
                3,
                0.3,
                0.1,
                id="piso-whole-steps",
            ),
            pytest.param(
                {"algorithm": "PISO", "end_time": 0.25, "delta_t": 0.1},
                3,
                0.25,
                0.05,
                id="piso-shortened-last-step",
            ),
            pytest.param(
                {
                    "algorithm": "PIMPLE",
                    "end_time": 0.2,
                    "delta_t": 0.1,
                    "residual": {"p": 1e20, "U": 1e20},
                },
                2,
                0.2,
                0.1,
                id="pimple-ignores-convergence",
            ),
        ],
    )
    def test_final_state_matches_stop_rule(
        self,
        tmp_path: Path,
        options: dict[str, Any],
        last_index: int,
        last_time: float,
        last_delta_t: float,
    ) -> None:
        """Step indices run from one; only SIMPLE may stop early.

        A transient run always ends at ``endTime``, shortening the last
        step when ``endTime`` is not a multiple of ``deltaT``.
        """
        steps = list(
            Runner.from_config(build_flow_case(tmp_path, **options)).iterate()
        )
        assert [step.index for step in steps] == list(range(1, last_index + 1))
        assert steps[-1].time == pytest.approx(last_time)
        assert steps[-1].delta_t == pytest.approx(last_delta_t)

    def test_run_returns_last_iterated_step(self, tmp_path: Path) -> None:
        """``run`` and the last yielded state describe the same step."""
        config = build_flow_case(tmp_path, end_time=2)
        last = Runner.from_config(config).run()
        assert last.index == 2
        assert last.time == pytest.approx(2.0)


class TestErrorHandling:
    """Run failures include step context and protect existing output."""

    @pytest.mark.parametrize("via_runner", [False, True])
    def test_pressure_failure_notes_field_and_step_once(
        self, tmp_path: Path, via_runner: bool
    ) -> None:
        config = build_flow_case(tmp_path, walls="noSlip")
        data = config.model_dump(by_alias=True)
        solution = data["simulator"]["fvSolution"]
        solution["solvers"]["p"].update(maxIter=1, tolerance=1e-14)
        solution["SIMPLE"]["nNonOrthogonalCorrectors"] = 1
        runner = Runner.from_config(GridfoamConfig.model_validate(data))
        case = runner.prepare()
        case.fields[VELOCITY].data.requires_grad_(True)

        with pytest.raises(RuntimeError, match="did not converge") as info:
            if via_runner:
                next(runner.iterate(case))
            else:
                case.step(1, 1.0, 1.0, 1.0)
        assert info.value.__notes__ == [
            "while solving p, corrector 1",
            "at step 1, time 1, deltaT 1",
        ]

    def test_rerun_without_overwrite_is_rejected(self, tmp_path: Path) -> None:
        config = build_flow_case(tmp_path, overwrite=False)
        Runner.from_config(config).run()
        with pytest.raises(FileExistsError, match="output already exists"):
            Runner.from_config(config)

    def test_rerun_with_overwrite_succeeds(self, tmp_path: Path) -> None:
        config = build_flow_case(tmp_path)
        Runner.from_config(config).run()
        assert (tmp_path / "out").is_dir()
        assert Runner.from_config(config).run().index == 1
