"""Finite division and OpenFOAM numeric floors."""

from __future__ import annotations

from collections.abc import Callable
from math import sqrt

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from torch import Tensor

from gridfoam.utils.constants import (
    FLOAT32_BIG,
    FLOAT32_VSMALL,
    FLOAT64_BIG,
    FLOAT64_VSMALL,
)
from gridfoam.utils.safe import (
    great_like,
    rootvsmall_like,
    safe_positive_reciprocal,
    safe_reciprocal,
    safe_unit_vector,
    small_like,
    vsmall_like,
)


def _vectors() -> Tensor:
    return torch.tensor(
        [[3.0, 0.0, 4.0], [0.0, 0.0, 0.0], [-2.0, 0.0, 0.0]],
        dtype=torch.float64,
    )


def _signed() -> Tensor:
    return torch.tensor([4.0, 0.0, -2.0], dtype=torch.float64)


class TestNumerics:
    """Unit vectors, reciprocals and dtype floors on CPU."""

    def test_unit_vector_normalizes_and_keeps_zero(self) -> None:
        """A zero vector stays zero instead of becoming NaN."""
        result = safe_unit_vector(_vectors())
        expected = torch.tensor(
            [[0.6, 0.0, 0.8], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
            dtype=torch.float64,
        )
        torch.testing.assert_close(result, expected)

    def test_positive_reciprocal_drops_non_positive(self) -> None:
        values = torch.tensor([4.0, 0.0, -2.0, 0.5], dtype=torch.float64)
        result = safe_positive_reciprocal(values)
        expected = torch.tensor([0.25, 0.0, 0.0, 2.0], dtype=torch.float64)
        torch.testing.assert_close(result, expected)

    def test_reciprocal_keeps_sign_and_zero(self) -> None:
        result = safe_reciprocal(_signed())
        expected = torch.tensor([0.25, 0.0, -0.5], dtype=torch.float64)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize(
        ("reciprocal", "negative_gradient"),
        [(safe_positive_reciprocal, 0.0), (safe_reciprocal, -0.25)],
    )
    def test_masked_reciprocal_has_finite_gradient_at_zero(
        self, reciprocal: Callable[[Tensor], Tensor], negative_gradient: float
    ) -> None:
        values = _signed().requires_grad_()
        (gradient,) = torch.autograd.grad(reciprocal(values).sum(), values)
        expected = values.new_tensor([-1.0 / 16, 0.0, negative_gradient])
        torch.testing.assert_close(gradient, expected)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize(
        ("floor", "references"),
        [
            pytest.param(
                small_like,
                {
                    torch.float32: float(torch.finfo(torch.float32).eps),
                    torch.float64: float(torch.finfo(torch.float64).eps),
                },
                id="small",
            ),
            pytest.param(
                vsmall_like,
                {torch.float32: FLOAT32_VSMALL, torch.float64: FLOAT64_VSMALL},
                id="vsmall",
            ),
            pytest.param(
                rootvsmall_like,
                {
                    torch.float32: sqrt(FLOAT32_VSMALL),
                    torch.float64: sqrt(FLOAT64_VSMALL),
                },
                id="rootvsmall",
            ),
            pytest.param(
                great_like,
                {torch.float32: FLOAT32_BIG, torch.float64: FLOAT64_BIG},
                id="great",
            ),
        ],
    )
    def test_floor_is_a_scalar_of_the_dtype_constant(
        self,
        floor: Callable[[Tensor], Tensor],
        references: dict[torch.dtype, float],
        dtype: torch.dtype,
    ) -> None:
        values = torch.zeros(2, dtype=dtype)
        result = floor(values)
        expected = torch.tensor(references[dtype], dtype=dtype)
        torch.testing.assert_close(result, expected)
        assert result.shape == ()

    @pytest.mark.gpu
    def test_unit_vector_matches_cuda(self) -> None:
        assert_matches_cuda(safe_unit_vector, _vectors())

    @pytest.mark.gpu
    def test_positive_reciprocal_matches_cuda(self) -> None:
        values = torch.tensor([4.0, 0.0, -2.0, 0.5], dtype=torch.float64)
        assert_matches_cuda(safe_positive_reciprocal, values)

    @pytest.mark.gpu
    def test_reciprocal_matches_cuda(self) -> None:
        assert_matches_cuda(safe_reciprocal, _signed())

    @pytest.mark.gpu
    def test_floors_match_cuda(self) -> None:
        values = torch.zeros(2, dtype=torch.float64)
        assert_matches_cuda(small_like, values)
        assert_matches_cuda(rootvsmall_like, values)
        assert_matches_cuda(great_like, values)
        assert_matches_cuda(vsmall_like, values)
