"""FieldRequirement: merging the checks several modules ask of a field."""

from __future__ import annotations

from gridfoam.runner.physics_modules import FieldRequirement
from gridfoam.utils.dimensions import dimViscosity


class TestNumerics:
    def test_requirements_merge_every_check(self) -> None:
        merged = FieldRequirement(shape=(), solved=True) | FieldRequirement(
            dimViscosity, transient=True
        )
        assert merged == FieldRequirement(
            dimViscosity, (), solved=True, transient=True
        )
