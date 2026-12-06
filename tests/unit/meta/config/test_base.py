"""Alias handling and immutability shared by every case fragment."""

from __future__ import annotations

import pytest
from pydantic import Field, ValidationError

from gridfoam.meta.config.base import OpenFoamModel


class _Fragment(OpenFoamModel):
    write_interval: int = Field(default=1, alias="writeInterval")


class TestErrorHandling:
    def test_assignment_to_a_parsed_fragment_is_rejected(self) -> None:
        fragment = _Fragment.model_validate({"writeInterval": 2})
        with pytest.raises(ValidationError, match="frozen"):
            fragment.write_interval = 3  # pyrefly: ignore [read-only]


class TestNumerics:
    def test_openfoam_alias_is_read_into_the_snake_case_attribute(
        self,
    ) -> None:
        fragment = _Fragment.model_validate({"writeInterval": 3})
        assert fragment.write_interval == 3

    def test_snake_case_attribute_name_is_not_a_yaml_key(self) -> None:
        fragment = _Fragment.model_validate({"write_interval": 3})
        assert fragment.write_interval == 1

    def test_dump_writes_the_openfoam_alias(self) -> None:
        fragment = _Fragment.model_validate({"writeInterval": 2})
        assert fragment.model_dump() == {"writeInterval": 2}
