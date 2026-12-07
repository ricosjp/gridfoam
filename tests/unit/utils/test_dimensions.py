"""OpenFOAM dimension sets and compatibility checks."""

from __future__ import annotations

import pytest

from gridfoam.utils.dimensions import (
    DimensionMismatchError,
    assert_compatible,
    dimArea,
    dimDensity,
    dimKinematicPressure,
    dimLength,
    dimless,
    dimPressure,
    dimTime,
    dimVelocity,
    dimViscosity,
    to_dimensions,
)


class TestErrorHandling:
    """Unrecognized inputs and unequal exponents."""

    @pytest.mark.parametrize(
        "value",
        [
            [0, 1],
            "[0 1]",
            "0 1 -1 0 0 0 0",
        ],
    )
    def test_rejects_malformed_dimension_set(self, value: object) -> None:
        with pytest.raises(ValueError, match="dimensionSet"):
            to_dimensions(value)

    def test_rejects_non_numeric_exponent(self) -> None:
        with pytest.raises(ValueError, match="float"):
            to_dimensions("[a 0 0 0 0 0 0]")

    @pytest.mark.parametrize("value", [None, 3, b"[0 1 -1 0 0 0 0]"])
    def test_rejects_unsupported_type(self, value: object) -> None:
        with pytest.raises(TypeError, match="dimensionSet"):
            to_dimensions(value)

    def test_mismatch_message_names_the_context(self) -> None:
        with pytest.raises(DimensionMismatchError, match="grad:"):
            assert_compatible(dimLength, dimTime, "grad")

    def test_mismatch_message_without_context_lists_both(self) -> None:
        with pytest.raises(DimensionMismatchError, match=" and "):
            assert_compatible(dimLength, dimTime)


class TestNumerics:
    """Bracket, sequence and symbol forms of the same exponents."""

    @pytest.mark.parametrize(
        "value",
        [
            "[0 1 -1 0 0 0 0]",
            [0, 1, -1, 0, 0, 0, 0],
            {"L": 1, "T": -1},
        ],
    )
    def test_velocity_forms_agree(self, value: object) -> None:
        assert to_dimensions(value) == dimLength / dimTime
        assert to_dimensions(value) == dimVelocity

    def test_zero_exponents_are_dimensionless(self) -> None:
        assert to_dimensions("[0 0 0 0 0 0 0]") == dimless

    def test_derived_constants_are_products_of_base_sets(self) -> None:
        assert dimLength * dimLength == dimArea
        assert dimArea / dimTime == dimViscosity
        assert dimPressure / dimDensity == dimKinematicPressure

    def test_dimension_tensor_is_returned_unchanged(self) -> None:
        assert to_dimensions(dimVelocity) is dimVelocity

    def test_equal_dimensions_are_compatible(self) -> None:
        assert_compatible(dimVelocity, to_dimensions("[0 1 -1 0 0 0 0]"), "U")
