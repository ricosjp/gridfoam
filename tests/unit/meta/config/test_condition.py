"""Boundary-condition variants and field dimension parsing."""

from __future__ import annotations

import pytest

from gridfoam.meta.config.condition import (
    ConditionConfig,
    ExternalWallHeatFluxTemperatureConfig,
    OptionalValueBoundaryConfig,
    TotalPressureBoundaryConfig,
)
from gridfoam.meta.enums import (
    BoundaryConditionType,
    DomainBoundaryPatch,
    ExternalWallHeatFluxMode,
)
from gridfoam.utils.dimensions import dimVelocity, dimViscosity


class TestErrorHandling:
    """Missing fields and inconsistent wall-layer lists."""

    @pytest.mark.parametrize("gamma", [0.0, -1.0])
    def test_total_pressure_gamma_must_be_positive(self, gamma: float) -> None:
        with pytest.raises(ValueError, match="greater than 0"):
            TotalPressureBoundaryConfig.model_validate(
                {
                    "type": "totalPressure",
                    "patches": ["inlet"],
                    "value": 12.5,
                    "gamma": gamma,
                }
            )

    def test_fixed_value_requires_value(self) -> None:
        with pytest.raises(ValueError, match="Field required"):
            ConditionConfig.model_validate(
                {
                    "internal": 0.0,
                    "dimension": "[0 0 0 0 0 0 0]",
                    "boundary": {
                        "inlet": {
                            "type": "fixedValue",
                            "patches": ["inlet"],
                        }
                    },
                }
            )

    def test_unknown_boundary_type(self) -> None:
        with pytest.raises(ValueError):
            ConditionConfig.model_validate(
                {
                    "internal": 0.0,
                    "dimension": "[0 0 0 0 0 0 0]",
                    "boundary": {
                        "wall": {"type": "slippery", "patches": ["wall"]}
                    },
                }
            )

    def test_dimension_string_must_have_seven_exponents(self) -> None:
        with pytest.raises(ValueError, match="dimensionSet"):
            ConditionConfig.model_validate(
                {"internal": 0.0, "dimension": "[0 1]"}
            )

    @pytest.mark.parametrize(
        ("payload", "match"),
        [
            ({"mode": "power"}, "power mode requires Q"),
            ({"mode": "flux"}, "flux mode requires q"),
            (
                {"mode": "coefficient", "h": 1.0},
                "coefficient mode requires h and Ta",
            ),
            (
                {
                    "mode": "power",
                    "Q": 1.0,
                    "thicknessLayers": [0.1],
                    "kappaLayers": [1.0, 2.0],
                },
                "same length",
            ),
        ],
    )
    def test_external_wall_mode_fields(
        self, payload: dict[str, object], match: str
    ) -> None:
        data = {
            "type": "externalWallHeatFluxTemperature",
            "patches": ["wall"],
            **payload,
        }
        with pytest.raises(ValueError, match=match):
            ExternalWallHeatFluxTemperatureConfig.model_validate(data)


class TestNumerics:
    """Parsed values, patches and dimensions."""

    def test_velocity_condition(self) -> None:
        config = ConditionConfig.model_validate(
            {
                "internal": [1.0, 0.0, 0.0],
                "dimension": "[0 1 -1 0 0 0 0]",
                "export": False,
                "boundary": {
                    "inlet": {
                        "type": "fixedValue",
                        "patches": ["domain:xMinus"],
                        "value": [1.0, 0.0, 0.0],
                    },
                    "wall": {
                        "type": "zeroGradient",
                        "patches": ["domain:yMinus"],
                    },
                },
            }
        )
        inlet = config.boundary["inlet"]
        assert config.dimension == dimVelocity
        assert config.export is False
        assert config.internal == [1.0, 0.0, 0.0]
        assert inlet.type is BoundaryConditionType.FIXED_VALUE
        assert inlet.value == [1.0, 0.0, 0.0]
        assert inlet.patches == [DomainBoundaryPatch.X_MINUS]
        wall = config.boundary["wall"]
        assert wall.type is BoundaryConditionType.ZERO_GRADIENT
        assert wall.patches == [DomainBoundaryPatch.Y_MINUS]

    def test_symbol_map_dimension(self) -> None:
        config = ConditionConfig.model_validate(
            {
                "internal": 1.0e-3,
                "dimension": {"L": 2, "T": -1},
            }
        )
        assert config.dimension == dimViscosity
        assert config.internal == pytest.approx(1.0e-3)

    def test_optional_inlet_velocity(self) -> None:
        omitted = OptionalValueBoundaryConfig.model_validate(
            {
                "type": "pressureInletOutletVelocity",
                "patches": ["outlet"],
            }
        )
        supplied = OptionalValueBoundaryConfig.model_validate(
            {
                "type": "pressureInletOutletVelocity",
                "patches": ["outlet"],
                "value": [0.0, 1.0, 0.0],
            }
        )
        assert omitted.value is None
        assert supplied.value == [0.0, 1.0, 0.0]

    def test_total_pressure_gamma(self) -> None:
        config = TotalPressureBoundaryConfig.model_validate(
            {
                "type": "totalPressure",
                "patches": ["inlet"],
                "value": 12.5,
                "gamma": 1.4,
            }
        )
        assert config.value == pytest.approx(12.5)
        assert config.gamma == pytest.approx(1.4)

    def test_wall_function_coefficient(self) -> None:
        config = ConditionConfig.model_validate(
            {
                "internal": 0.0,
                "dimension": "[0 2 -1 0 0 0 0]",
                "boundary": {
                    "wall": {
                        "type": "nutkWallFunction",
                        "patches": ["wall"],
                        "Cmu": 0.08,
                        "kappa": 0.4,
                    }
                },
            }
        )
        wall = config.boundary["wall"]
        assert wall.type is BoundaryConditionType.NUT_K_WALL_FUNCTION
        assert wall.Cmu == pytest.approx(0.08)
        assert wall.kappa == pytest.approx(0.4)

    def test_external_wall_flux(self) -> None:
        config = ExternalWallHeatFluxTemperatureConfig.model_validate(
            {
                "type": "externalWallHeatFluxTemperature",
                "mode": "flux",
                "patches": ["domain:yMinus"],
                "q": 12.5,
                "thicknessLayers": [0.25],
                "kappaLayers": [2.0],
                "relaxation": 0.5,
            }
        )
        assert config.mode is ExternalWallHeatFluxMode.FLUX
        assert config.q == pytest.approx(12.5)
        assert config.thickness_layers == [0.25]
        assert config.kappa_layers == [2.0]
        assert config.relaxation == pytest.approx(0.5)
        assert config.patches == [DomainBoundaryPatch.Y_MINUS]
