"""Residual records, norms and convergence tests."""

from __future__ import annotations

import dataclasses
import logging

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from torch import Tensor

from gridfoam.linalg._residual import ResidualNorm, magnitude
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.performance import (
    NORM_SMALL,
    ResidualMonitor,
    ScalarPerformance,
    SolverPerformance,
    component_field_names,
    is_singular,
    iteration_limit,
)
from gridfoam.meta.enums import NormType


def _chain(device: torch.device | str = "cpu") -> LduSystem:
    """Symmetric three-cell chain with unequal row sums."""
    opts = {"dtype": torch.float64, "device": device}
    return LduSystem.from_couplings(
        torch.tensor([3.0, 4.0, 5.0], **opts),
        torch.tensor([0, 1], device=device),
        torch.tensor([1, 2], device=device),
        torch.tensor([-1.0, -2.0], **opts),
        torch.tensor([-1.0, -2.0], **opts),
    )


def _vector(value: float) -> Tensor:
    return torch.tensor([value], dtype=torch.float64)


class TestNumerics:
    @pytest.mark.parametrize(
        ("norm", "expected"),
        [(NormType.L_1, 7.0), (NormType.L_2, 5.0), (NormType.L_inf, 4.0)],
    )
    def test_magnitude_matches_norm(
        self, norm: NormType, expected: float
    ) -> None:
        field = torch.tensor([3.0, -4.0, 0.0], dtype=torch.float64)
        assert magnitude(field, norm) == pytest.approx(expected)

    def test_normalized_residual_divides_by_factor(self) -> None:
        residual = torch.tensor([1.0, -1.0, 0.0], dtype=torch.float64)
        system = _chain()
        psi = torch.zeros(3, dtype=torch.float64)
        source = torch.tensor([1.0, 1.0, 2.0], dtype=torch.float64)
        norm = ResidualNorm.prepare(
            NormType.L_1, system, psi, source, system.amul(psi), None
        )
        assert norm.normalize(residual).tolist() == [0.5]

    @pytest.mark.parametrize("norm", list(NormType))
    def test_uniform_psi_leaves_only_source_term(self, norm: NormType) -> None:
        system = _chain()
        psi = torch.full((3,), 2.0, dtype=torch.float64)
        source = torch.tensor([1.0, 0.0, -1.0], dtype=torch.float64)
        a_psi = system.amul(psi)
        factor = ResidualNorm.prepare(
            norm, system, psi, source, a_psi, None
        ).system_factor
        expected = magnitude(source - a_psi, norm) + NORM_SMALL
        assert factor == pytest.approx(expected)

    def test_zero_system_factor_is_norm_small(self) -> None:
        zeros = torch.zeros(3, dtype=torch.float64)
        empty = torch.empty(0, dtype=torch.int64)
        values = torch.empty(0, dtype=torch.float64)
        system = LduSystem.from_couplings(zeros, empty, empty, values, values)
        factor = ResidualNorm.prepare(
            NormType.L_1, system, zeros, zeros, zeros, None
        ).system_factor
        assert factor == NORM_SMALL

    @pytest.mark.parametrize(
        ("final", "initial", "tolerance", "rel_tol", "expected"),
        [
            (1e-7, 1.0, 1e-6, 0.0, True),
            (1e-5, 1.0, 1e-6, 0.0, False),
            (1e-3, 1.0, 1e-6, 1e-2, True),
            (1e-2, 1.0, 1e-6, 1e-2, False),
            (2e-2, 1.0, 1e-6, 1e-2, False),
            (1e-6, 1.0, 1e-6, 0.0, False),
            (1e-3, 1.0, 1e-6, 1e-21, False),
        ],
    )
    def test_converged_against_absolute_or_relative_tolerance(
        self,
        final: float,
        initial: float,
        tolerance: float,
        rel_tol: float,
        expected: bool,
    ) -> None:
        """Both bounds are strict, and ``rel_tol <= NORM_SMALL`` is off."""
        monitor = ResidualMonitor(_vector(initial), tolerance, rel_tol)
        assert monitor.update(_vector(final), 1).converged is expected

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_is_singular_uses_dtype_tiny(self, dtype: torch.dtype) -> None:
        tiny = float(torch.finfo(dtype).tiny)
        assert is_singular(0.0, dtype)
        assert is_singular(-0.5 * tiny, dtype)
        assert not is_singular(2.0 * tiny, dtype)

    def test_float32_tiny_is_not_singular_in_float64(self) -> None:
        value = float(torch.finfo(torch.float32).tiny)
        assert not is_singular(value, torch.float64)

    @pytest.mark.parametrize(
        ("max_iter", "min_iter", "expected"),
        [(0, 0, 1), (10, 0, 10), (3, 7, 7), (0, 2, 2)],
    )
    def test_iteration_limit_honors_min_iter_and_runs_once(
        self, max_iter: int, min_iter: int, expected: int
    ) -> None:
        assert iteration_limit(max_iter, min_iter) == expected

    @pytest.mark.parametrize(
        ("n_components", "expected"),
        [
            (1, ("U",)),
            (2, ("Ux", "Uy")),
            (3, ("Ux", "Uy", "Uz")),
            (4, ("U_0", "U_1", "U_2", "U_3")),
        ],
    )
    def test_component_field_names_label_each_component(
        self, n_components: int, expected: tuple[str, ...]
    ) -> None:
        assert component_field_names("U", n_components) == expected

    def test_performance_scalar_properties_reduce_components(self) -> None:
        record = SolverPerformance.combine(
            "PCG",
            [
                ScalarPerformance(
                    1.0, 1e-3, 4, converged=True, stopped_by_rel_tol=True
                ),
                ScalarPerformance(2.0, 1e-4, 7, converged=False),
                ScalarPerformance(0.5, 1e-2, 2, converged=True, singular=True),
            ],
        )
        assert record.n_components == 3
        assert record.initial_residual == 2.0
        assert record.final_residual == 1e-2
        assert record.n_iterations == 7
        assert not record.converged
        assert record.singular
        assert record.stopped_by_rel_tol

    def test_performance_from_scalar_holds_one_component(self) -> None:
        item = ScalarPerformance(1.0, 0.1, 3, converged=True)
        record = SolverPerformance.from_scalar("GAMG", item)
        assert record.components == (item,)
        assert record.converged
        assert not record.singular

    def test_performance_log_reports_each_component(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        record = SolverPerformance.combine(
            "PBiCGStab",
            [
                ScalarPerformance(1.0, 1e-8, 2, converged=True),
                ScalarPerformance(1.0, 1e-8, 3, converged=True),
            ],
        )
        with caplog.at_level(logging.INFO, logger="gridfoam.linalg"):
            record.log("U")
        assert "Solving for Ux" in caplog.text
        assert "Solving for Uy" in caplog.text
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    @pytest.mark.parametrize(
        ("singular", "message"),
        [(True, "p is singular"), (False, "p did not converge")],
    )
    def test_performance_log_warns_on_failure(
        self,
        caplog: pytest.LogCaptureFixture,
        singular: bool,
        message: str,
    ) -> None:
        item = ScalarPerformance(1.0, 0.5, 9, singular=singular)
        record = SolverPerformance.from_scalar("PCG", item)
        with caplog.at_level(logging.INFO, logger="gridfoam.linalg"):
            record.log("p")
        warnings = [
            r.getMessage()
            for r in caplog.records
            if r.levelno == logging.WARNING
        ]
        assert any(message in text for text in warnings)


class TestResidualMonitor:
    def test_start_records_the_initial_residual(self) -> None:
        record = ResidualMonitor(_vector(1.0), 1e-6, 0.1).start()
        assert record == ScalarPerformance(1.0, 1.0, 0, False)

    @pytest.mark.parametrize(("min_iter", "expected"), [(0, True), (1, False)])
    def test_converged_start_returns_only_without_min_iter(
        self, min_iter: int, expected: bool
    ) -> None:
        monitor = ResidualMonitor(_vector(1e-8), 1e-6, 0.0, min_iter)
        assert monitor.start().converged
        assert monitor.stops(monitor.start()) is expected

    def test_update_tests_the_relative_tolerance_against_initial(
        self,
    ) -> None:
        monitor = ResidualMonitor(_vector(2.0), 1e-12, 0.1)
        assert not monitor.update(_vector(0.3), 1).converged
        record = monitor.update(_vector(0.1), 2)
        assert record == ScalarPerformance(
            2.0, 0.1, 2, True, stopped_by_rel_tol=True
        )

    def test_update_meeting_absolute_tolerance_clears_rel_tol_flag(
        self,
    ) -> None:
        monitor = ResidualMonitor(_vector(2.0), 1e-3, 0.1)
        record = monitor.update(_vector(1e-4), 2)
        assert record == ScalarPerformance(
            2.0, 1e-4, 2, True, stopped_by_rel_tol=False
        )

    def test_stops_only_after_min_iter(self) -> None:
        monitor = ResidualMonitor(_vector(1.0), 0.5, 0.0, min_iter=3)
        assert not monitor.stops(monitor.update(_vector(0.1), 2))
        assert monitor.stops(monitor.update(_vector(0.1), 3))

    def test_as_singular_keeps_the_residuals(self) -> None:
        record = ScalarPerformance(1.0, 0.5, 4, False)
        assert record.as_singular() == ScalarPerformance(
            1.0, 0.5, 4, False, True
        )


class TestErrorHandling:
    def test_scalar_performance_assignment_raises(self) -> None:
        record = ScalarPerformance(1.0, 1.0)
        with pytest.raises(dataclasses.FrozenInstanceError):
            record.final_residual = 0.0  # type: ignore[misc]

    def test_empty_record_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one component"):
            SolverPerformance("PCG", ())

    def test_combine_without_components_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one component"):
            SolverPerformance.combine("PCG", [])

    @pytest.mark.parametrize("n_components", [0, -1])
    def test_component_names_non_positive_count_raises(
        self, n_components: int
    ) -> None:
        with pytest.raises(ValueError, match="positive"):
            component_field_names("U", n_components)


def _factor(psi: Tensor, source: Tensor) -> Tensor:
    system = _chain(psi.device)
    return ResidualNorm.prepare(
        NormType.L_2, system, psi, source, system.amul(psi), None
    ).denominators


@pytest.mark.gpu
def test_norm_factor_matches_cuda() -> None:
    psi = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
    source = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    assert_matches_cuda(_factor, psi, source)
