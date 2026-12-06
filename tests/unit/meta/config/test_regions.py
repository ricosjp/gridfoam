"""Region boxes, region names and the statistics queries over them."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from gridfoam.meta.config.regions import (
    BoxRegionConfig,
    RegionQueryConfig,
    RegionStatisticsConfig,
)
from gridfoam.meta.enums import RegionOperation, RegionType

_BOX = {"lower": [0.0, 0.0, 0.0], "upper": [1.0, 1.0, 1.0]}


def _query(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {"field": "T", "region": _BOX}
    data.update(overrides)
    return data


class TestErrorHandling:
    @pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
    def test_box_with_a_non_finite_bound_is_rejected(self, bad: float) -> None:
        with pytest.raises(ValidationError, match="must be finite"):
            BoxRegionConfig.model_validate(
                {"lower": [0.0, bad, 0.0], "upper": [1.0, 1.0, 1.0]}
            )

    @pytest.mark.parametrize("upper_y", [0.5, 0.2], ids=["equal", "below"])
    def test_box_upper_bound_not_above_the_lower_is_rejected(
        self, upper_y: float
    ) -> None:
        with pytest.raises(ValidationError, match="below upper bounds"):
            BoxRegionConfig.model_validate(
                {"lower": [0.0, 0.5, 0.0], "upper": [1.0, upper_y, 1.0]}
            )

    @pytest.mark.parametrize("name", ["", "1hot", "hot-zone", "hot zone"])
    def test_region_name_that_is_not_an_identifier_is_rejected(
        self, name: str
    ) -> None:
        with pytest.raises(ValidationError, match="pattern"):
            RegionQueryConfig.model_validate(_query(region=name))

    def test_empty_field_name_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="at least 1 character"):
            RegionQueryConfig.model_validate(_query(field=""))

    @pytest.mark.parametrize("component", [-1, 1.0, "0"])
    def test_component_that_is_not_a_non_negative_int_is_rejected(
        self, component: object
    ) -> None:
        with pytest.raises(ValidationError):
            RegionQueryConfig.model_validate(_query(component=component))

    def test_component_together_with_magnitude_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="component or magnitude"):
            RegionQueryConfig.model_validate(
                _query(field="U", component=0, magnitude=True)
            )

    @pytest.mark.parametrize("name", ["1hot", "hot-zone"])
    def test_query_name_that_is_not_an_identifier_is_rejected(
        self, name: str
    ) -> None:
        with pytest.raises(ValidationError, match="pattern"):
            RegionStatisticsConfig.model_validate({"queries": {name: _query()}})

    def test_query_named_time_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="reserved"):
            RegionStatisticsConfig.model_validate(
                {"queries": {"time": _query()}}
            )

    def test_statistics_without_queries_are_rejected(self) -> None:
        with pytest.raises(ValidationError, match="at least 1 item"):
            RegionStatisticsConfig.model_validate({"queries": {}})


class TestNumerics:
    def test_mapping_region_is_parsed_as_a_box(self) -> None:
        query = RegionQueryConfig.model_validate(_query())
        assert isinstance(query.region, BoxRegionConfig)
        assert query.region.type is RegionType.BOX
        assert query.region.upper == (1.0, 1.0, 1.0)

    @pytest.mark.parametrize("name", ["hot", "_zone2", "Inlet_A"])
    def test_string_region_is_kept_as_a_region_name(self, name: str) -> None:
        query = RegionQueryConfig.model_validate(_query(region=name))
        assert query.region == name

    def test_query_defaults_to_the_mean_of_the_whole_value(self) -> None:
        query = RegionQueryConfig.model_validate(_query())
        assert query.operation is RegionOperation.MEAN
        assert query.component is None
        assert query.magnitude is False

    def test_statistics_are_written_every_step_by_default(self) -> None:
        config = RegionStatisticsConfig.model_validate(
            {"queries": {"hot": _query()}}
        )
        assert config.write_interval == 1
