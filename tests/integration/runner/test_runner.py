"""Runner: the stop rule of a run and protection of its own output.

The overwrite rule itself is unit-tested in ``unit/runner/test_loader.py``;
here a real run checks that the files it writes are the ones detected.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from gridfoam.meta.config import GridfoamConfig
from gridfoam.runner.runner import Runner
from gridfoam.runner.state import RunState

type CaseFactory = Callable[..., GridfoamConfig]
type StepRunner = Callable[[GridfoamConfig], list[RunState]]


def _without_overwrite(config: GridfoamConfig) -> GridfoamConfig:
    """Copy of ``config`` that refuses to replace existing output."""
    simulator = config.simulator
    control = simulator.control
    output = control.output.model_copy(update={"overwrite_file": False})
    control = control.model_copy(update={"output": output})
    simulator = simulator.model_copy(update={"control": control})
    return config.model_copy(update={"simulator": simulator})


class TestNumerics:
    """The final state follows the algorithm's stop rule."""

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
        flow_case: CaseFactory,
        completed_steps: StepRunner,
        options: dict[str, object],
        last_index: int,
        last_time: float,
        last_delta_t: float,
    ) -> None:
        """Step indices run from one; only SIMPLE may stop early.

        A transient run always ends at ``endTime``, shortening the last
        step when ``endTime`` is not a multiple of ``deltaT``.
        """
        steps = completed_steps(flow_case(**options))
        assert [step.index for step in steps] == list(range(1, last_index + 1))
        assert steps[-1].time == pytest.approx(last_time)
        assert steps[-1].delta_t == pytest.approx(last_delta_t)

    def test_run_returns_last_iterated_step(
        self, flow_case: CaseFactory
    ) -> None:
        """``run`` and the last yielded state describe the same step."""
        config = flow_case(end_time=2)
        last = Runner.from_config(config).run()
        assert last.index == 2
        assert last.time == pytest.approx(2.0)


class TestErrorHandling:
    """Output that already exists is protected before any mesh is built."""

    def test_rerun_without_overwrite_is_rejected(
        self, flow_case: CaseFactory
    ) -> None:
        config = _without_overwrite(flow_case())
        Runner.from_config(config).run()
        with pytest.raises(FileExistsError, match="output already exists"):
            Runner.from_config(config)

    def test_rerun_with_overwrite_succeeds(
        self, flow_case: CaseFactory, tmp_path: Path
    ) -> None:
        config = flow_case()
        Runner.from_config(config).run()
        assert (tmp_path / "out").is_dir()
        assert Runner.from_config(config).run().index == 1
