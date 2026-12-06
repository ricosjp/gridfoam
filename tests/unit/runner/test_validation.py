"""Case reading and structural validation of fields, shapes and solvers."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.helpers.cases import build_flow_case

from gridfoam.fv.discretization import FvDiscretization
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.config.case import load_config
from gridfoam.runner._validation import read_config, validate_case
from gridfoam.utils.dimensions import DimensionMismatchError, dimless

ASSETS = Path(__file__).parents[3] / "assets"


def _replace_condition(
    config: GridfoamConfig, name: str, **update: object
) -> GridfoamConfig:
    conditions = dict(config.simulator.conditions)
    conditions[name] = conditions[name].model_copy(update=update)
    simulator = config.simulator.model_copy(update={"conditions": conditions})
    return config.model_copy(update={"simulator": simulator})


def _drop_condition(config: GridfoamConfig, name: str) -> GridfoamConfig:
    conditions = dict(config.simulator.conditions)
    del conditions[name]
    simulator = config.simulator.model_copy(update={"conditions": conditions})
    return config.model_copy(update={"simulator": simulator})


def _check(config: GridfoamConfig) -> None:
    validate_case(config, FvDiscretization(config.simulator.fv_schemes))


class TestErrorHandling:
    """Invalid fields, dimensions, solvers and missing files are rejected."""

    @pytest.mark.parametrize("name", ["U", "p"])
    def test_missing_required_field_is_rejected(
        self, tmp_path: Path, name: str
    ) -> None:
        config = _drop_condition(build_flow_case(tmp_path), name)
        with pytest.raises(ValueError, match=f"must include {name}"):
            _check(config)

    @pytest.mark.parametrize(
        ("name", "internal", "shape"),
        [
            ("U", 1.0, r"\(3,\)"),
            ("U", [1.0, 0.0], r"\(3,\)"),
            ("p", [0.0, 0.0, 0.0], r"\(\)"),
        ],
        ids=["scalar-velocity", "two-component-velocity", "vector-pressure"],
    )
    def test_wrong_component_shape_is_rejected(
        self,
        tmp_path: Path,
        name: str,
        internal: object,
        shape: str,
    ) -> None:
        config = _replace_condition(
            build_flow_case(tmp_path), name, internal=internal
        )
        with pytest.raises(ValueError, match=f"{name}: .*{shape}"):
            _check(config)

    @pytest.mark.parametrize("name", ["U", "p"])
    def test_wrong_dimension_is_rejected(
        self, tmp_path: Path, name: str
    ) -> None:
        config = _replace_condition(
            build_flow_case(tmp_path), name, dimension=dimless
        )
        with pytest.raises(DimensionMismatchError, match=name):
            _check(config)

    @pytest.mark.parametrize("name", ["U", "p"])
    def test_missing_solver_is_rejected(
        self, tmp_path: Path, name: str
    ) -> None:
        config = build_flow_case(tmp_path)
        solution = config.simulator.fv_solution
        solvers = {k: v for k, v in solution.solvers.items() if k != name}
        solution = solution.model_copy(update={"solvers": solvers})
        simulator = config.simulator.model_copy(
            update={"fv_solution": solution}
        )
        config = config.model_copy(update={"simulator": simulator})
        with pytest.raises(KeyError, match=name):
            _check(config)

    def test_local_euler_requires_rdeltat(self, tmp_path: Path) -> None:
        config = build_flow_case(tmp_path, algorithm="PISO", ddt="localEuler")
        with pytest.raises(ValueError, match="must include rDeltaT"):
            _check(config)

    @pytest.mark.parametrize(
        ("asset", "dropped"),
        [
            ("heat/simple_boussinesq.yaml", "T"),
            ("ras/simple_k_epsilon.yaml", "k"),
            ("ras/simple_k_epsilon.yaml", "epsilon"),
            ("ras/simple_spalart_allmaras.yaml", "nuTilda"),
        ],
        ids=["boussinesq-T", "k-epsilon-k", "k-epsilon-eps", "sa-nuTilda"],
    )
    def test_model_fields_are_required(self, asset: str, dropped: str) -> None:
        config = _drop_condition(load_config(ASSETS / asset), dropped)
        with pytest.raises(ValueError, match=f"must include {dropped}"):
            _check(config)

    def test_read_config_reports_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            read_config(tmp_path / "absent.yaml")


class TestNumerics:
    """Consistent cases pass validation; configs are read from YAML."""

    @pytest.mark.parametrize(
        "asset",
        [
            "laminar/simple.yaml",
            "laminar/piso.yaml",
            "laminar/pimple.yaml",
            "ras/simple_k_epsilon.yaml",
            "ras/simple_spalart_allmaras.yaml",
            "heat/simple_boussinesq.yaml",
            "heat/simple_wall_htc.yaml",
        ],
    )
    def test_bundled_asset_validates(self, asset: str) -> None:
        _check(load_config(ASSETS / asset))

    @pytest.mark.parametrize("algorithm", ["SIMPLE", "PISO", "PIMPLE"])
    def test_generated_channel_validates(
        self, tmp_path: Path, algorithm: str
    ) -> None:
        _check(build_flow_case(tmp_path, algorithm=algorithm))

    def test_local_euler_ignored_for_steady_run(self, tmp_path: Path) -> None:
        _check(build_flow_case(tmp_path, algorithm="SIMPLE", ddt="localEuler"))

    def test_read_config_revalidates_config(self, tmp_path: Path) -> None:
        config = build_flow_case(tmp_path)
        assert read_config(config) == config

    @pytest.mark.parametrize("kind", [str, Path], ids=["str", "Path"])
    def test_read_config_loads_yaml_path(self, kind: type) -> None:
        path = ASSETS / "laminar" / "simple.yaml"
        config = read_config(kind(path))
        assert config == load_config(path)
