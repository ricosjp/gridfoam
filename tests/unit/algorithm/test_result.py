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
        ("residual", "expected"),
        [(1e-4, True), (1e-3, True), (2e-3, False)],
        ids=["below", "equal", "above"],
    )
    def test_absolute_tolerance_decides_convergence(
        self, residual: float, expected: bool
    ) -> None:
        records = [_record("p", residual)]
        assert residuals_met(records, _control({"p": 1e-3})) is expected

    def test_empty_control_never_converges(self) -> None:
        assert not residuals_met([_record("p", 0.0)], _control({}))

    def test_controlled_field_without_a_solve_does_not_converge(self) -> None:
        control = _control({"p": 1e-3, "U": 1e-3})
        assert not residuals_met([_record("p", 0.0)], control)

    def test_latest_solve_of_a_field_decides(self) -> None:
        control = _control({"p": 1e-3})
        assert residuals_met([_record("p", 1.0), _record("p", 1e-4)], control)
        assert not residuals_met(
            [_record("p", 1e-4), _record("p", 1.0)], control
        )

    def test_vector_field_uses_its_largest_component(self) -> None:
        control = _control({"U": 1e-3})
        assert not residuals_met([_record("U", 1e-4, 5e-3, 0.0)], control)
        assert residuals_met([_record("U", 1e-4, 5e-4, 0.0)], control)

    def test_one_failing_field_prevents_convergence(self) -> None:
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
        ids=["below", "above", "no-baseline", "baseline-of-other-field"],
    )
    def test_relative_tolerance_needs_a_baseline_for_the_field(
        self,
        initial: float,
        baseline: dict[str, float] | None,
        expected: bool,
    ) -> None:
        """``relTol`` compares against ``initial_residuals[field]`` only.

        The absolute tolerance ``1e-6`` is never met, so convergence comes
        from the relative test alone.
        """
        control = _control({"p": {"tolerance": 1e-6, "relTol": 0.1}})
        met = residuals_met(
            [_record("p", initial)], control, initial_residuals=baseline
        )
        assert met is expected

    def test_zero_relative_tolerance_disables_the_relative_test(self) -> None:
        control = _control({"p": {"tolerance": 1e-6, "relTol": 0.0}})
        assert not residuals_met(
            [_record("p", 0.0001)], control, initial_residuals={"p": 1.0}
        )
