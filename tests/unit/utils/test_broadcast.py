"""Rank alignment of a vector onto a higher-rank tensor."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from torch import Tensor

from gridfoam.utils.broadcast import broadcast_to


def _vector() -> Tensor:
    return torch.tensor([2.0, -3.0], dtype=torch.float64)


class TestErrorHandling:
    """Ranks other than one or the target rank."""

    @pytest.mark.parametrize(
        ("shape", "like_shape"),
        [((2, 3), (4, 5, 6)), ((), (4,)), ((2, 3, 4), (5,))],
    )
    @pytest.mark.untyped_input
    def test_rejects_rank_neither_one_nor_target(
        self, shape: tuple[int, ...], like_shape: tuple[int, ...]
    ) -> None:
        tensor = torch.zeros(shape, dtype=torch.float64)
        like = torch.zeros(like_shape, dtype=torch.float64)
        with pytest.raises(ValueError, match="cannot broadcast"):
            broadcast_to(tensor, like)


class TestNumerics:
    """Trailing singletons against a reshape of the same vector."""

    @pytest.mark.parametrize("like_shape", [(4, 5), (4, 5, 6)])
    def test_vector_gains_trailing_singletons(
        self, like_shape: tuple[int, ...]
    ) -> None:
        tensor = _vector()
        like = torch.zeros(like_shape, dtype=torch.float64)
        result = broadcast_to(tensor, like)
        expected = tensor.reshape(tensor.shape[0], *([1] * (like.dim() - 1)))
        torch.testing.assert_close(result, expected)

    def test_same_rank_is_returned_unchanged(self) -> None:
        tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
        like = torch.zeros(5, 2, dtype=torch.float64)
        result = broadcast_to(tensor, like)
        torch.testing.assert_close(result, tensor)

    @pytest.mark.gpu
    def test_vector_broadcast_matches_cuda(self) -> None:
        """The same reshape on CUDA agrees with CPU."""
        like = torch.zeros(4, 5, dtype=torch.float64)
        assert_matches_cuda(broadcast_to, _vector(), like)
