"""Pre-run validation and overwrite protection of ``load_case``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from tests.helpers.cases import build_flow_case

from gridfoam.io.paths import (
    grid_snapshot_path,
    snapshot_dir,
    snapshot_series_path,
)
from gridfoam.meta.config import GridfoamConfig
from gridfoam.runner._loader import load_case


def _protect(config: GridfoamConfig) -> GridfoamConfig:
    output = config.simulator.control.output.model_copy(
        update={"overwrite_file": False}
    )
    control = config.simulator.control.model_copy(update={"output": output})
    simulator = config.simulator.model_copy(update={"control": control})
    return config.model_copy(update={"simulator": simulator})


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")


class TestErrorHandling:
    """Cases with bad schedules or existing output are refused."""

    def test_nonintegral_steady_interval_is_rejected(
        self, tmp_path: Path
    ) -> None:
        config = build_flow_case(tmp_path)
        control = config.simulator.control.model_copy(
            update={"write_interval": 0.5}
        )
        simulator = config.simulator.model_copy(update={"control": control})
        config = config.model_copy(update={"simulator": simulator})
        with pytest.raises(ValueError, match="integer"):
            load_case(config)

    def test_missing_pressure_is_rejected(self, tmp_path: Path) -> None:
        """One case shows ``validate_case`` runs; its rules are in
        ``test_validation.py``."""
        config = build_flow_case(tmp_path)
        conditions = dict(config.simulator.conditions)
        del conditions["p"]
        simulator = config.simulator.model_copy(
            update={"conditions": conditions}
        )
        config = config.model_copy(update={"simulator": simulator})
        with pytest.raises(ValueError, match="must include p"):
            load_case(config)

    @pytest.mark.parametrize(
        "locate",
        [
            lambda out: grid_snapshot_path(out, 0),
            snapshot_series_path,
            lambda out: snapshot_dir(out) / "fields_000001.npz",
            lambda out: out.output_dir / f"{out.base_name}_000001.vtu",
            lambda out: out.output_dir / f"{out.base_name}_000001.vtp",
            lambda out: out.output_dir / f"{out.base_name}_series.pvd",
        ],
        ids=["grid", "series", "fields", "vtu", "vtp", "pvd"],
    )
    def test_existing_output_without_overwrite_is_rejected(
        self,
        tmp_path: Path,
        locate: Callable[[object], Path],
    ) -> None:
        config = _protect(build_flow_case(tmp_path))
        _touch(locate(config.simulator.control.output))
        with pytest.raises(FileExistsError, match="output already exists"):
            load_case(config)


class TestNumerics:
    """Acceptable cases are returned as read."""

    def test_load_case_returns_validated_config(self, tmp_path: Path) -> None:
        config = build_flow_case(tmp_path)
        assert load_case(config) == config

    def test_empty_output_directory_is_accepted(self, tmp_path: Path) -> None:
        config = _protect(build_flow_case(tmp_path))
        assert load_case(config) == config

    def test_existing_output_is_ignored_when_overwriting(
        self, tmp_path: Path
    ) -> None:
        config = build_flow_case(tmp_path)
        output = config.simulator.control.output
        _touch(grid_snapshot_path(output, 0))
        assert load_case(config) == config

    def test_overwrite_check_ignores_other_base_names(
        self, tmp_path: Path
    ) -> None:
        config = _protect(build_flow_case(tmp_path))
        output = config.simulator.control.output
        _touch(output.output_dir / "other_000001.vtu")
        assert load_case(config) == config
