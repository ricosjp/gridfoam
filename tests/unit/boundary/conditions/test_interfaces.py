"""Contracts every packaged boundary condition fulfills."""

from __future__ import annotations

import inspect

import pytest

# Importing the factory loads every packaged condition module.
import gridfoam.boundary.conditions.factory  # noqa: F401
from gridfoam.boundary.conditions.basic import (
    CalculatedBC,
    DirichletBC,
    EmptyBC,
)
from gridfoam.boundary.conditions.interfaces import (
    BoundaryCondition,
    CoupledBoundaryCondition,
    LocalBoundaryCondition,
)


def _packaged_conditions() -> set[type[BoundaryCondition]]:
    """Concrete subclasses defined in ``gridfoam``, not in test stubs."""
    found: set[type[BoundaryCondition]] = set()
    pending = list(BoundaryCondition.__subclasses__())
    while pending:
        cls = pending.pop()
        pending.extend(cls.__subclasses__())
        if cls.__module__.startswith("gridfoam.") and not inspect.isabstract(
            cls
        ):
            found.add(cls)
    return found


class TestNumerics:
    def test_every_condition_is_either_local_or_coupled(self) -> None:
        # correct_coupled_boundary evaluates exactly these two contracts;
        # a condition outside both would never be evaluated.
        conditions = _packaged_conditions()
        local = {c for c in conditions if issubclass(c, LocalBoundaryCondition)}
        coupled = {
            c for c in conditions if issubclass(c, CoupledBoundaryCondition)
        }
        assert local | coupled == conditions
        assert not local & coupled

    @pytest.mark.parametrize(
        ("flag", "default", "exceptions"),
        [
            ("evaluated", True, {EmptyBC}),
            ("implicit", True, {CalculatedBC}),
            ("binds_value", False, {DirichletBC}),
        ],
    )
    def test_flag_differs_from_its_default_only_where_expected(
        self,
        flag: str,
        default: bool,
        exceptions: set[type[BoundaryCondition]],
    ) -> None:
        assert getattr(BoundaryCondition, flag) is default
        differing = {
            condition
            for condition in _packaged_conditions()
            if getattr(condition, flag) != default
        }
        assert differing == exceptions
