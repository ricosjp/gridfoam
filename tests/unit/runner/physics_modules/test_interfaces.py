"""FieldRequirement: merging the checks several modules ask of a field."""

from __future__ import annotations

import pytest

from gridfoam.runner.physics_modules import FieldRequirement
from gridfoam.utils.dimensions import dimless, dimViscosity


class TestNumerics:
    def test_requirements_merge_every_check(self) -> None:
        merged = FieldRequirement(
            shape=(), solved=True, memory=True
        ) | FieldRequirement(dimViscosity, transient=True, reported=True)
        assert merged == FieldRequirement(
            dimViscosity,
            (),
            solved=True,
            transient=True,
            memory=True,
            reported=True,
        )

    def test_equal_requirements_merge(self) -> None:
        requirement = FieldRequirement(dimViscosity, ())
        assert requirement | requirement == requirement

    def test_conflicting_dimensions_raise(self) -> None:
        with pytest.raises(ValueError, match="dimension"):
            _ = FieldRequirement(dimViscosity) | FieldRequirement(dimless)

    def test_conflicting_shapes_raise(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            _ = FieldRequirement(shape=()) | FieldRequirement(shape=(3,))
