"""Kinematic presets multiply, divide, and reject a mismatched dimension."""

from __future__ import annotations

import pytest
from phlower_tensor.utils.exceptions import DimensionIncompatibleError
from tests.helpers.grids import refined_grid

from gridfoam.core.fields import CellField
from gridfoam.utils.dimensions import (
    DimensionMismatchError,
    assert_compatible,
    dimAcceleration,
    dimArea,
    dimKinematicPressure,
    dimLength,
    dimless,
    dimTemperature,
    dimTime,
    dimVelocity,
    dimViscosity,
    dimVolume,
    dimVolumetricFlux,
    to_dimensions,
)


def test_kinematic_presets_match_openfoam_dimensions() -> None:
    """Velocity, pressure, flux, and viscosity use kinematic exponents."""
    assert dimVelocity == dimLength / dimTime
    assert dimKinematicPressure == dimArea / (dimTime * dimTime)
    assert dimVolumetricFlux == dimVolume / dimTime
    assert dimViscosity == dimArea / dimTime
    assert dimless == to_dimensions([0, 0, 0, 0, 0, 0, 0])


def test_products_and_quotients_propagate_exponents() -> None:
    """Length over time is velocity; velocity times area is volumetric flux."""
    velocity = dimLength / to_dimensions({"T": 1})
    assert velocity == dimVelocity

    flux = dimVelocity * to_dimensions({"L": 2})
    assert flux == dimVolumetricFlux


def test_assert_compatible_accepts_equal_dimensions() -> None:
    """Equal dimension sets pass the compatibility check."""
    assert_compatible(dimVelocity, dimLength / dimTime, "velocity")


def test_assert_compatible_raises_on_mismatch() -> None:
    """Velocity and kinematic pressure are not one dimension set."""
    with pytest.raises(DimensionMismatchError):
        assert_compatible(
            dimVelocity,
            dimKinematicPressure,
            "velocity vs pressure",
        )


def test_to_dimensions_uses_the_explicit_exponents() -> None:
    """A symbol map, a bracket string, and seven exponents parse as given."""
    assert to_dimensions({"Theta": 1}) == dimTemperature
    assert to_dimensions("[0 1 -1 0 0 0 0]") == dimVelocity
    assert to_dimensions([0, 2, -1, 0, 0, 0, 0]) == dimViscosity


def test_pressure_over_length_is_acceleration() -> None:
    """Dividing kinematic pressure by length yields acceleration."""
    acceleration = dimKinematicPressure / dimLength
    assert acceleration == dimAcceleration
    assert acceleration == to_dimensions({"L": 1, "T": -2})


def test_cellfield_addition_rejects_a_different_dimension() -> None:
    """Adding two cell fields requires one shared dimension set."""
    grid = refined_grid()
    velocity = CellField.zeros(grid, dimVelocity, (3,))
    pressure = CellField.zeros(grid, dimKinematicPressure, (3,))
    with pytest.raises(DimensionIncompatibleError):
        _ = velocity + pressure
