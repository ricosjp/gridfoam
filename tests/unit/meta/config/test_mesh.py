"""Fluxel domain validation and refinement boxes."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import TypeAdapter

from gridfoam.meta.config.mesh import (
    AxisProjectedFluxelConfig,
    CylindricalDomainConfig,
    FluxelConfig,
    RefinementRegionConfig,
)
from gridfoam.meta.enums import (
    CoordinateSystem,
    ImmersedBoundaryMethodType,
    MeshMotion,
)

_ADAPTER = TypeAdapter(FluxelConfig)


def _cartesian(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "domain": {
            "coordinate_system": "cartesian",
            "lower": [0.0, 0.0, 0.0],
            "upper": [1.0, 1.0, 1.0],
        },
        "root_resolution": [2, 2, 1],
        "target_level": 0,
        "n_leaf_refinement": 0,
        "ibm_type": "axis_projected",
    }
    data.update(overrides)
    return data


class TestErrorHandling:
    """Boxes that do not contain a cell, and an incomplete ghost mesh."""

    @pytest.mark.parametrize(
        "bounds",
        [
            {"min": [0.0, 0.0, 0.0], "max": [0.0, 1.0, 1.0]},
            {"min": [1.0, 0.0, 0.0], "max": [0.0, 1.0, 1.0]},
        ],
    )
    def test_refinement_min_must_be_below_max(
        self, bounds: dict[str, list[float]]
    ) -> None:
        with pytest.raises(ValueError, match="min must be less than max"):
            RefinementRegionConfig.model_validate({**bounds, "level": 1})

    def test_rejects_negative_refinement_level(self) -> None:
        data: dict[str, object] = {
            "min": [0.0, 0.0, 0.0],
            "max": [1.0, 1.0, 1.0],
            "level": -1,
        }
        with pytest.raises(ValueError, match="greater than or equal to 0"):
            RefinementRegionConfig.model_validate(data)

    def test_ghost_cell_without_seed_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="fluid_seed_point"):
            _ADAPTER.validate_python(_cartesian(ibm_type="ghost_cell"))

    def test_rejects_unknown_coordinate_system(self) -> None:
        data = _cartesian()
        domain = data["domain"]
        assert isinstance(domain, dict)
        domain["coordinate_system"] = "spherical"
        with pytest.raises(ValueError, match="cartesian"):
            _ADAPTER.validate_python(data)


class TestNumerics:
    """Parsed boxes, periodicity and the ghost-cell seed."""

    def test_axis_projected_config_parses_motion_and_refinement_boxes(
        self,
    ) -> None:
        config = AxisProjectedFluxelConfig.model_validate(
            _cartesian(
                motion="dynamic",
                periodic=[True, False, True],
                mesh_path="body.stl",
                refinement_regions=[
                    {
                        "name": "wake",
                        "min": [0.0, 0.0, 0.0],
                        "max": [0.5, 0.25, 1.0],
                        "level": 2,
                    },
                    {
                        "min": [0.5, 0.0, 0.0],
                        "max": [1.0, 1.0, 1.0],
                        "level": 1,
                    },
                ],
            )
        )
        assert config.ibm_type is ImmersedBoundaryMethodType.AXIS_PROJECTED
        assert config.motion is MeshMotion.DYNAMIC
        assert config.periodic == (True, False, True)
        assert config.mesh_path == Path("body.stl")
        assert config.domain.coordinate_system is CoordinateSystem.CARTESIAN
        assert config.get_refinement_regions() == [
            ((0.0, 0.0, 0.0), (0.5, 0.25, 1.0), 2),
            ((0.5, 0.0, 0.0), (1.0, 1.0, 1.0), 1),
        ]

    def test_cylindrical_ghost_cell_parses_domain_and_seed(self) -> None:
        config = _ADAPTER.validate_python(
            {
                "domain": {
                    "coordinate_system": "cylindrical",
                    "origin": [0.0, 0.0, 0.0],
                    "r_min": 0.25,
                    "r_max": 1.0,
                    "theta_start": 0.0,
                    "theta_extent": 1.5,
                    "z_min": 0.0,
                    "z_max": 2.0,
                },
                "root_resolution": [4, 8, 2],
                "target_level": 1,
                "n_leaf_refinement": 0,
                "ibm_type": "ghost_cell",
                "fluid_seed_point": [0.5, 0.0, 0.5],
                "refinement_regions": [
                    {
                        "min": [0.3, 0.0, 0.0],
                        "max": [0.6, 0.2, 1.0],
                        "level": 2,
                    }
                ],
            }
        )
        domain = config.domain
        assert isinstance(domain, CylindricalDomainConfig)
        assert config.ibm_type is ImmersedBoundaryMethodType.GHOST_CELL
        assert config.fluid_seed_point == (0.5, 0.0, 0.5)
        assert domain.r_min == pytest.approx(0.25)
        assert domain.r_max == pytest.approx(1.0)
        assert domain.theta_extent == pytest.approx(1.5)
        assert config.root_resolution == (4, 8, 2)
        assert config.get_refinement_regions() == [
            ((0.3, 0.0, 0.0), (0.6, 0.2, 1.0), 2)
        ]
