"""Residual control over the latest solve of each field."""

from __future__ import annotations

import pytest
from pydantic import TypeAdapter

from gridfoam.algorithm.result import residuals_met
from gridfoam.linalg.performance import (
    ScalarPerformance,
    SolveRecord,
    SolverPerformance,
)
from gridfoam.meta.config import ResidualControlMap
from gridfoam.meta.field_names import FieldName

_CONTROL = TypeAdapter(ResidualControlMap)


def _record(name: str, *initial: float) -> SolveRecord:
    components = tuple(
        ScalarPerformance(initial_residual=value, final_residual=0.0)
        for value in initial
    )
    return SolveRecord(FieldName(name), SolverPerformance("PCG", components))


def _control(raw: dict[str, object]) -> ResidualControlMap:
    return _CONTROL.validate_python(raw)


class TestNumerics:
    @pytest.mark.parametrize(
        ("residual", "expected"), [(1e-4, True), (1e-3, True), (2e-3, False)]
    )
    def test_absolute_tolerance_decides_convergence(
        self, residual: float, expected: bool
    ) -> None:
        records = [_record("p", residual)]
        assert residuals_met(records, _control({"p": 1e-3})) is expected

    def test_bare_number_is_absolute_tolerance(self) -> None:
        control = _control({"p": 1e-3})
        assert control["p"].tolerance == 1e-3
        assert control["p"].rel_tol == 0.0

    def test_empty_control_never_converges(self) -> None:
        assert not residuals_met([_record("p", 0.0)], _control({}))

    def test_missing_field_does_not_converge(self) -> None:
        control = _control({"p": 1e-3, "U": 1e-3})
        assert not residuals_met([_record("p", 0.0)], control)

    def test_latest_solve_of_field_wins(self) -> None:
        control = _control({"p": 1e-3})
        assert residuals_met([_record("p", 1.0), _record("p", 1e-4)], control)
        assert not residuals_met(
            [_record("p", 1e-4), _record("p", 1.0)], control
        )

    def test_vector_uses_largest_component(self) -> None:
        control = _control({"U": 1e-3})
        assert not residuals_met([_record("U", 1e-4, 5e-3, 0.0)], control)
        assert residuals_met([_record("U", 1e-4, 5e-4, 0.0)], control)

    def test_every_field_must_pass(self) -> None:
        control = _control({"p": 1e-3, "U": 1e-3})
        records = [_record("p", 1e-4), _record("U", 1e-2)]
        assert not residuals_met(records, control)

    @pytest.mark.parametrize(
        ("initial", "baseline", "expected"),
        [
            (0.05, {"p": 1.0}, True),
            (0.2, {"p": 1.0}, False),
            (0.05, None, False),
            (0.05, {"U": 1.0}, False),
        ],
    )
    def test_relative_tolerance_decides_convergence(
        self,
        initial: float,
        baseline: dict[str, float] | None,
        expected: bool,
    ) -> None:
        control = _control({"p": {"tolerance": 1e-6, "relTol": 0.1}})
        met = residuals_met(
            [_record("p", initial)], control, initial_residuals=baseline
        )
        assert met is expected

    def test_zero_relative_tolerance_is_disabled(self) -> None:
        control = _control({"p": {"tolerance": 1e-6, "relTol": 0.0}})
        assert not residuals_met(
            [_record("p", 0.0001)], control, initial_residuals={"p": 1.0}
        )
