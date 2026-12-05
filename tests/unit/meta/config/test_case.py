"""Case-file validation and one laminar ``GridfoamConfig``."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path

import pytest
import torch
import yaml

from gridfoam.meta.config.case import GridfoamConfig, load_config
from gridfoam.meta.config.property import NewtonianTransportConfig
from gridfoam.meta.enums import (
    ApplicationType,
    LaminarModelType,
    RadiationModelType,
)


def _output() -> dict[str, object]:
    return {"output_dir": "outputs/case", "base_name": "case"}


def _control(**overrides: object) -> dict[str, object]:
    control: dict[str, object] = {
        "deltaT": 1.0,
        "endTime": 2,
        "writeInterval": 1,
        "precision": "float64",
        "output": _output(),
    }
    control.update(overrides)
    return control


def _fluxel() -> dict[str, object]:
    return {
        "domain": {
            "coordinate_system": "cartesian",
            "lower": [0.0, 0.0, 0.0],
            "upper": [1.0, 0.1, 0.1],
        },
        "root_resolution": [4, 2, 1],
        "target_level": 0,
        "n_leaf_refinement": 0,
        "ibm_type": "axis_projected",
    }


def _scalar(name: str, field: str) -> dict[str, object]:
    return {
        "name": name,
        "field": field,
        "type": "scalarTransport",
        "flux": None,
        "diffusivity": {"type": "constant", "value": 1.0},
    }


def _laminar_dict() -> dict[str, object]:
    """Steady laminar channel settings that satisfy flow validation."""
    return {
        "simulator": {
            "application": "incompressibleFlow",
            "control": _control(),
            "fvSchemes": {
                "ddtSchemes": {"default": "steadyState"},
                "gradSchemes": {"default": "Gauss linear"},
                "divSchemes": {
                    "default": "none",
                    "div(phi,U)": "Gauss upwind",
                },
                "laplacianSchemes": {"default": "Gauss linear orthogonal"},
            },
            "fvSolution": {
                "solvers": {
                    "p": {
                        "solver": "PCG",
                        "preconditioner": "diagonal",
                        "tolerance": 1.0e-6,
                    },
                    "U": {"solver": "PBiCGStab", "tolerance": 1.0e-5},
                },
                "SIMPLE": {"residualControl": {"p": 1.0e-4, "U": 1.0e-4}},
            },
            "conditions": {
                "U": {
                    "dimension": "[0 1 -1 0 0 0 0]",
                    "internal": [1.0, 0.0, 0.0],
                    "boundary": {
                        "inlet": {
                            "type": "fixedValue",
                            "patches": ["domain:xMinus"],
                            "value": [1.0, 0.0, 0.0],
                        }
                    },
                },
                "p": {
                    "dimension": "[0 2 -2 0 0 0 0]",
                    "internal": 0.0,
                },
            },
            "properties": {
                "transport": {"type": "Newtonian", "nu": 0.01},
                "turbulence": {
                    "simulationType": "laminar",
                    "model": "Stokes",
                },
            },
            "device": "cpu",
        },
        "fluxel": _fluxel(),
    }


def _equations_dict() -> dict[str, object]:
    return {
        "simulator": {
            "application": "equations",
            "control": _control(deltaT=0.1, endTime=0.2, precision="float32"),
            "fvSolution": {
                "solvers": {"psi": {"solver": "PCG", "tolerance": 1.0e-6}},
            },
            "conditions": {
                "psi": {
                    "dimension": "[0 0 0 0 0 0 0]",
                    "internal": 1.0,
                }
            },
            "equations": [_scalar("passive", "psi")],
        },
        "fluxel": _fluxel(),
    }


def _simulator(case: Mapping[str, object]) -> dict[str, object]:
    simulator = case["simulator"]
    assert isinstance(simulator, dict)
    return simulator


def _put(
    case: dict[str, object], *keys: str, value: object
) -> dict[str, object]:
    copied = deepcopy(case)
    cursor: object = copied
    for key in keys[:-1]:
        assert isinstance(cursor, dict)
        cursor = cursor[key]
    assert isinstance(cursor, dict)
    cursor[keys[-1]] = value
    return copied


class TestErrorHandling:
    """Cross-field rules that reject a case dictionary."""

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "missing.yaml")

    def test_incomplete_yaml(self, tmp_path: Path) -> None:
        path = tmp_path / "case.yaml"
        path.write_text("simulator: {}\nfluxel: {}\n", encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(path)

    def test_flow_requires_properties(self) -> None:
        case = _put(_laminar_dict(), "simulator", "properties", value=None)
        with pytest.raises(ValueError, match="requires properties"):
            GridfoamConfig.model_validate(case)

    def test_flow_requires_one_algorithm(self) -> None:
        case = _put(
            _laminar_dict(), "simulator", "fvSolution", "SIMPLE", value=None
        )
        with pytest.raises(ValueError, match="exactly one of"):
            GridfoamConfig.model_validate(case)

    def test_flow_rejects_two_algorithms(self) -> None:
        case = _put(
            _laminar_dict(), "simulator", "fvSolution", "PISO", value={}
        )
        with pytest.raises(ValueError, match="only one of"):
            GridfoamConfig.model_validate(case)

    @pytest.mark.parametrize(
        ("key", "value"),
        [("deltaT", 0.1), ("endTime", 1.5)],
    )
    def test_simple_requires_unit_step_and_integer_end(
        self, key: str, value: float
    ) -> None:
        """SIMPLE treats ``endTime / deltaT`` as a whole iteration count."""
        case = _put(_laminar_dict(), "simulator", "control", key, value=value)
        with pytest.raises(ValueError, match="deltaT=1.0 and integer endTime"):
            GridfoamConfig.model_validate(case)

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"adjustTimeStep": True, "maxCo": 0.5}, "cannot adjust deltaT"),
            ({"writeInterval": 2.5, "writeControl": "runTime"}, "integer it"),
        ],
        ids=["adjust", "fractional-write"],
    )
    def test_simple_counts_iterations(
        self, overrides: dict[str, object], match: str
    ) -> None:
        """SIMPLE steps and writes are whole iteration counts."""
        case = _laminar_dict()
        for key, value in overrides.items():
            case = _put(case, "simulator", "control", key, value=value)
        with pytest.raises(ValueError, match=match):
            GridfoamConfig.model_validate(case)

    def test_boussinesq_requires_temperature(self) -> None:
        case = _put(
            _laminar_dict(),
            "simulator",
            "properties",
            "boussinesq",
            value={"beta": 1.0e-3, "TRef": 300.0, "Pr": 0.7, "Prt": 0.85},
        )
        with pytest.raises(ValueError, match="scalar cell field T"):
            GridfoamConfig.model_validate(case)

    def test_radiation_requires_boussinesq(self) -> None:
        case = _put(
            _laminar_dict(),
            "simulator",
            "properties",
            "radiation",
            value={"model": "P1"},
        )
        with pytest.raises(ValueError, match="requires boussinesq"):
            GridfoamConfig.model_validate(case)

    def test_repeated_equation_name(self) -> None:
        case = _equations_dict()
        simulator = _simulator(case)
        conditions = simulator["conditions"]
        assert isinstance(conditions, dict)
        conditions["other"] = {
            "dimension": "[0 0 0 0 0 0 0]",
            "internal": 0.0,
        }
        simulator["equations"] = [
            _scalar("passive", "psi"),
            _scalar("passive", "other"),
        ]
        with pytest.raises(ValueError, match="passive is repeated"):
            GridfoamConfig.model_validate(case)

    def test_two_equations_one_field(self) -> None:
        case = _equations_dict()
        _simulator(case)["equations"] = [
            _scalar("passive", "psi"),
            _scalar("other", "psi"),
        ]
        with pytest.raises(ValueError, match="multiple equations solve psi"):
            GridfoamConfig.model_validate(case)

    def test_equation_needs_a_cell_field(self) -> None:
        case = _put(
            _equations_dict(),
            "simulator",
            "equations",
            value=[_scalar("passive", "missing")],
        )
        with pytest.raises(ValueError, match="needs cell field missing"):
            GridfoamConfig.model_validate(case)

    def test_reserved_equation_name(self) -> None:
        case = _laminar_dict()
        simulator = _simulator(case)
        conditions = simulator["conditions"]
        assert isinstance(conditions, dict)
        conditions["psi"] = {
            "dimension": "[0 0 0 0 0 0 0]",
            "internal": 0.0,
        }
        simulator["equations"] = [_scalar("momentum", "psi")]
        with pytest.raises(ValueError, match="reserved by flow"):
            GridfoamConfig.model_validate(case)

    def test_equation_cannot_replace_a_flow_unknown(self) -> None:
        case = _put(
            _laminar_dict(),
            "simulator",
            "equations",
            value=[_scalar("extra", "U")],
        )
        with pytest.raises(ValueError, match="replaces flow field U"):
            GridfoamConfig.model_validate(case)

    def test_equations_application_needs_an_equation(self) -> None:
        case = _put(_equations_dict(), "simulator", "equations", value=[])
        with pytest.raises(ValueError, match="needs an equation"):
            GridfoamConfig.model_validate(case)

    def test_equations_application_rejects_coupling(self) -> None:
        case = _put(
            _equations_dict(), "simulator", "fvSolution", "SIMPLE", value={}
        )
        with pytest.raises(ValueError, match="no pressure-velocity algorithm"):
            GridfoamConfig.model_validate(case)

    def test_equations_application_rejects_potential_flow(self) -> None:
        case = _put(
            _equations_dict(),
            "simulator",
            "fvSolution",
            "potentialFlow",
            value={},
        )
        with pytest.raises(ValueError, match="potentialFlow needs"):
            GridfoamConfig.model_validate(case)

    def test_equations_application_rejects_courant_control(self) -> None:
        case = _equations_dict()
        control = _simulator(case)["control"]
        assert isinstance(control, dict)
        control["adjustTimeStep"] = True
        control["maxCo"] = 0.5
        with pytest.raises(ValueError, match="needs a flux"):
            GridfoamConfig.model_validate(case)

    def test_equations_application_rejects_flow_reports(self) -> None:
        case = _put(
            _equations_dict(),
            "simulator",
            "post_processing",
            value={"continuityError": {}},
        )
        with pytest.raises(ValueError, match="incompressibleFlow"):
            GridfoamConfig.model_validate(case)

    def test_equations_application_rejects_flux(self) -> None:
        equation = _scalar("passive", "psi")
        equation["flux"] = "phi"
        case = _put(
            _equations_dict(), "simulator", "equations", value=[equation]
        )
        with pytest.raises(ValueError, match="has no flux"):
            GridfoamConfig.model_validate(case)

    def test_flow_properties_requires_a_properties_block(self) -> None:
        config = GridfoamConfig.model_validate(_equations_dict())
        with pytest.raises(ValueError, match="no flow properties"):
            _ = config.simulator.flow_properties


class TestNumerics:
    """A valid laminar case and its parsed controls."""

    def test_laminar_dict(self) -> None:
        config = GridfoamConfig.model_validate(_laminar_dict())
        properties = config.simulator.flow_properties
        assert (
            config.simulator.application is ApplicationType.INCOMPRESSIBLE_FLOW
        )
        transport = properties.transport
        assert isinstance(transport, NewtonianTransportConfig)
        assert transport.nu == pytest.approx(0.01)
        assert properties.turbulence.model is LaminarModelType.STOKES
        assert config.simulator.fv_solution.SIMPLE is not None
        assert config.simulator.fv_solution.PISO is None
        assert config.simulator.control.n_steps == 2
        assert config.simulator.dtype is torch.float64
        assert config.simulator.torch_device == torch.device("cpu")
        assert config.fluxel.root_resolution == (4, 2, 1)

    def test_load_config(self, tmp_path: Path) -> None:
        path = tmp_path / "case.yaml"
        path.write_text(
            yaml.safe_dump(_laminar_dict()),
            encoding="utf-8",
        )
        loaded = load_config(path)
        loaded_transport = loaded.simulator.flow_properties.transport
        assert isinstance(loaded_transport, NewtonianTransportConfig)
        assert loaded_transport.nu == pytest.approx(0.01)
        assert loaded.simulator.control.n_steps == 2
        assert loaded.simulator.dtype is torch.float64

    def test_boussinesq_with_temperature_accepts_radiation(self) -> None:
        """P1 radiation is allowed once Boussinesq and ``T`` are both set."""
        case = _laminar_dict()
        simulator = _simulator(case)
        conditions = simulator["conditions"]
        assert isinstance(conditions, dict)
        conditions["T"] = {
            "dimension": "[0 0 0 1 0 0 0]",
            "internal": 300.0,
        }
        properties = simulator["properties"]
        assert isinstance(properties, dict)
        properties["boussinesq"] = {
            "beta": 3.0e-3,
            "TRef": 300.0,
            "Pr": 0.7,
            "Prt": 0.85,
        }
        properties["radiation"] = {"model": "P1", "a": 0.2}
        config = GridfoamConfig.model_validate(case)
        heat = config.simulator.flow_properties
        assert heat.boussinesq is not None
        assert heat.boussinesq.beta == pytest.approx(3.0e-3)
        assert heat.boussinesq.t_ref == pytest.approx(300.0)
        assert heat.radiation is not None
        assert heat.radiation.model is RadiationModelType.P1
        assert heat.radiation.absorptivity == pytest.approx(0.2)

    def test_user_scalar_beside_laminar_flow(self) -> None:
        case = _laminar_dict()
        simulator = _simulator(case)
        conditions = simulator["conditions"]
        assert isinstance(conditions, dict)
        conditions["psi"] = {
            "dimension": "[0 0 0 0 0 0 0]",
            "internal": 0.0,
        }
        simulator["equations"] = [_scalar("passive", "psi")]
        config = GridfoamConfig.model_validate(case)
        equation = config.simulator.equations[0]
        assert equation.name == "passive"
        assert equation.field == "psi"
        assert equation.flux is None
