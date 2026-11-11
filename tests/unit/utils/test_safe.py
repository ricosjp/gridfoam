"""Finite division and OpenFOAM numeric floors."""

from __future__ import annotations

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

    def test_unit_vector_and_zero(self) -> None:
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

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_small_like(self, dtype: torch.dtype) -> None:
        values = torch.zeros(2, dtype=dtype)
        expected = torch.tensor(float(torch.finfo(dtype).eps), dtype=dtype)
        torch.testing.assert_close(small_like(values), expected)
        assert small_like(values).shape == ()

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_rootvsmall_like(self, dtype: torch.dtype) -> None:
        floor = FLOAT64_VSMALL if dtype is torch.float64 else FLOAT32_VSMALL
        values = torch.zeros(1, dtype=dtype)
        expected = torch.tensor(sqrt(floor), dtype=dtype)
        torch.testing.assert_close(rootvsmall_like(values), expected)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_great_like(self, dtype: torch.dtype) -> None:
        ceiling = FLOAT64_BIG if dtype is torch.float64 else FLOAT32_BIG
        values = torch.zeros(1, dtype=dtype)
        expected = torch.tensor(ceiling, dtype=dtype)
        torch.testing.assert_close(great_like(values), expected)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_vsmall_like(self, dtype: torch.dtype) -> None:
        floor = FLOAT64_VSMALL if dtype is torch.float64 else FLOAT32_VSMALL
        values = torch.zeros(1, dtype=dtype)
        expected = torch.tensor(floor, dtype=dtype)
        torch.testing.assert_close(vsmall_like(values), expected)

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
