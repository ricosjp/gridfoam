"""Copies of NumPy geometry arrays into torch tensors."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from torch import Tensor

from gridfoam.core.grid._array_convert import to_bool, to_float, to_index


def _as_float(values: Tensor) -> Tensor:
    array = values.detach().cpu().numpy()
    return to_float(array, dtype=values.dtype, device=values.device)


def _as_index(values: Tensor) -> Tensor:
    array = values.detach().cpu().numpy()
    return to_index(array, device=values.device)


class TestErrorHandling:
    """Values that cannot become a numeric tensor."""

    def test_float_conversion_of_none_raises(self) -> None:
        with pytest.raises(TypeError):
            to_float(None, dtype=torch.float64, device=torch.device("cpu"))  # type: ignore[arg-type]


class TestNumerics:
    """Copied dtype, device and independence from the NumPy buffer."""

    def test_float_copy_keeps_values_dtype_and_is_independent(self) -> None:
        source = np.array([[1.0, 2.0], [3.0, 4.0]])
        copied = to_float(
            source, dtype=torch.float32, device=torch.device("cpu")
        )
        torch.testing.assert_close(
            copied, torch.tensor(source, dtype=torch.float32)
        )
        assert copied.dtype is torch.float32
        source[0, 0] = 99.0
        assert copied[0, 0].item() == pytest.approx(1.0)

    def test_index_copy_is_int64_and_independent(self) -> None:
        numbers = np.array([2, 5, 7])
        indexed = to_index(numbers, device=torch.device("cpu"))
        assert indexed.dtype is torch.int64
        torch.testing.assert_close(indexed, torch.tensor(numbers))
        numbers[0] = 0
        assert int(indexed[0]) == 2

    def test_bool_copy_is_bool_and_independent(self) -> None:
        flags = np.array([True, False, True])
        boolean = to_bool(flags, device=torch.device("cpu"))
        assert boolean.dtype is torch.bool
        torch.testing.assert_close(boolean, torch.tensor(flags))
        flags[0] = False
        assert bool(boolean[0])

    @pytest.mark.gpu
    def test_float_copy_matches_cuda(self) -> None:
        values = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        assert_matches_cuda(_as_float, values)

    @pytest.mark.gpu
    def test_index_copy_matches_cuda(self) -> None:
        values = torch.tensor([2, 5, 7])
        assert_matches_cuda(_as_index, values)
