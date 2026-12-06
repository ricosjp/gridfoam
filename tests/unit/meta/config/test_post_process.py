"""Force-coefficient axes and post-processing intervals."""

from __future__ import annotations

import pytest

from gridfoam.meta.config.post_process import (
    ForceCoeffConfig,
    PostProcessingConfig,
)
from gridfoam.meta.enums import DomainBoundaryPatch, ForceCoordMode


def _force(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "patches": ["re:wall.*", "domain:yMinus"],
        "rho": 1.25,
        "magUInf": 10.0,
        "Aref": 2.0,
        "lRef": 0.5,
        "local_coord": {
            "drag_dir": [1.0, 0.0, 0.0],
            "lift_dir": [0.0, 1.0, 0.0],
            "center_of_rotation": [0.0, 0.0, 0.0],
        },
    }
    data.update(overrides)
    return data


class TestErrorHandling:
    """Ambiguous axes, non-positive references and reserved query names."""

    @pytest.mark.parametrize(
        "coord",
        [
            {
                "drag_dir": [1.0, 0.0, 0.0],
                "lift_dir": [0.0, 1.0, 0.0],
                "pitch_axis": [0.0, 0.0, 1.0],
                "center_of_rotation": [0.0, 0.0, 0.0],
            },
            {
                "drag_dir": [1.0, 0.0, 0.0],
                "center_of_rotation": [0.0, 0.0, 0.0],
            },
        ],
    )
    def test_coord_rejects_both_or_neither_second_axis(
        self, coord: dict[str, object]
    ) -> None:
        with pytest.raises(ValueError, match="exactly one of lift_dir"):
            ForceCoeffConfig.model_validate(_force(local_coord=coord))

    @pytest.mark.parametrize(
        ("key", "value"),
        [("rho", 0.0), ("magUInf", -1.0), ("Aref", 0.0), ("lRef", 0.0)],
    )
    def test_rejects_non_positive_reference(
        self, key: str, value: float
    ) -> None:
        with pytest.raises(ValueError, match="greater than 0"):
            ForceCoeffConfig.model_validate(_force(**{key: value}))

    def test_rejects_write_interval_below_one(self) -> None:
        with pytest.raises(ValueError, match="greater than or equal to 1"):
            PostProcessingConfig.model_validate(
                {"continuityError": {"writeInterval": 0}}
            )

    def test_rejects_region_query_named_time(self) -> None:
        with pytest.raises(ValueError, match="reserved"):
            PostProcessingConfig.model_validate(
                {
                    "regionStatistics": {
                        "queries": {
                            "time": {
                                "field": "T",
                                "region": {
                                    "lower": [0.0, 0.0, 0.0],
                                    "upper": [1.0, 1.0, 1.0],
                                },
                            }
                        }
                    }
                }
            )

    def test_rejects_region_query_with_component_and_magnitude(self) -> None:
        with pytest.raises(ValueError, match="component or magnitude"):
            PostProcessingConfig.model_validate(
                {
                    "regionStatistics": {
                        "queries": {
                            "hot": {
                                "field": "U",
                                "component": 0,
                                "magnitude": True,
                                "region": {
                                    "lower": [0.0, 0.0, 0.0],
                                    "upper": [1.0, 1.0, 1.0],
                                },
                            }
                        }
                    }
                }
            )


class TestNumerics:
    """Inferred axes and parsed report intervals."""

    @pytest.mark.parametrize(
        ("extra", "mode"),
        [
            ({"lift_dir": [0.0, 1.0, 0.0]}, ForceCoordMode.DRAG_LIFT),
            ({"pitch_axis": [0.0, 0.0, 1.0]}, ForceCoordMode.DRAG_PITCH),
        ],
    )
    def test_mode_is_inferred_from_the_axis_name(
        self, extra: dict[str, list[float]], mode: ForceCoordMode
    ) -> None:
        coord = {
            "drag_dir": [1.0, 0.0, 0.0],
            "center_of_rotation": [0.25, 0.0, 0.0],
            **extra,
        }
        config = ForceCoeffConfig.model_validate(
            _force(local_coord=coord, writeInterval=5, surfaceIntegration=False)
        )
        assert config.local_coord.mode is mode
        assert config.local_coord.drag_dir == (1.0, 0.0, 0.0)
        assert config.local_coord.center_of_rotation == (0.25, 0.0, 0.0)
        assert config.rho == pytest.approx(1.25)
        assert config.mag_u_ref == pytest.approx(10.0)
        assert config.a_ref == pytest.approx(2.0)
        assert config.l_ref == pytest.approx(0.5)
        assert config.write_interval == 5
        assert config.surface_integration is False
        assert config.patches[1] is DomainBoundaryPatch.Y_MINUS

    def test_all_reports_parse_their_intervals(self) -> None:
        config = PostProcessingConfig.model_validate(
            {
                "forceCoeff": _force(),
                "continuityError": {"writeInterval": 4},
                "solverInfo": {"fields": ["p", "U"], "writeInterval": 2},
                "regionStatistics": {
                    "writeInterval": 3,
                    "queries": {
                        "hot": {
                            "field": "T",
                            "operation": "integral",
                            "magnitude": True,
                            "region": {
                                "lower": [0.0, 0.0, 0.0],
                                "upper": [1.0, 0.5, 1.0],
                            },
                        }
                    },
                },
            }
        )
        assert config.force_coeff is not None
        assert config.force_coeff.local_coord.mode is ForceCoordMode.DRAG_LIFT
        assert config.continuity_error is not None
        assert config.continuity_error.write_interval == 4
        assert config.solver_info is not None
        assert config.solver_info.fields == ["p", "U"]
        assert config.solver_info.write_interval == 2
        assert config.region_statistics is not None
        query = config.region_statistics.queries["hot"]
        assert query.operation == "integral"
        assert query.magnitude is True
        assert query.region.lower == (0.0, 0.0, 0.0)
        assert query.region.upper == (1.0, 0.5, 1.0)
        assert config.region_statistics.write_interval == 3
