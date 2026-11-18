"""Batched 3 by 3 tensor algebra of the turbulence closures."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from torch import Tensor

from gridfoam.physics.turbulence._tensor import (
    dev_symm,
    dev_two_symm,
    double_dot,
    mag_sqr,
    skew,
    symm,
)

DTYPE = torch.float64


def _random(*batch: int, seed: int = 0) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*batch, 3, 3, generator=generator, dtype=DTYPE)


def _trace(tensor: Tensor) -> Tensor:
    return torch.diagonal(tensor, dim1=-2, dim2=-1).sum(dim=-1)


class TestNumerics:
    def test_symm_of_a_known_matrix(self) -> None:
        grad = torch.tensor(
            [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]],
            dtype=DTYPE,
        )
        expected = torch.tensor(
            [[[1.0, 3.0, 5.0], [3.0, 5.0, 7.0], [5.0, 7.0, 9.0]]],
            dtype=DTYPE,
        )
        torch.testing.assert_close(symm(grad), expected)

    def test_skew_of_a_known_matrix(self) -> None:
        grad = torch.tensor(
            [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]],
            dtype=DTYPE,
        )
        expected = torch.tensor(
            [[[0.0, -1.0, -2.0], [1.0, 0.0, -1.0], [2.0, 1.0, 0.0]]],
            dtype=DTYPE,
        )
        torch.testing.assert_close(skew(grad), expected)

    @pytest.mark.parametrize("batch", [(), (1,), (5,), (2, 4)])
    def test_symm_and_skew_split_the_matrix(
        self, batch: tuple[int, ...]
    ) -> None:
        grad = _random(*batch)
        torch.testing.assert_close(symm(grad) + skew(grad), grad)
        torch.testing.assert_close(symm(grad), symm(grad).transpose(-1, -2))
        torch.testing.assert_close(skew(grad), -skew(grad).transpose(-1, -2))

    def test_dev_symm_is_traceless_and_symmetric(self) -> None:
        deviator = dev_symm(_random(7))
        torch.testing.assert_close(
            _trace(deviator), torch.zeros(7, dtype=DTYPE), atol=1e-12, rtol=0
        )
        torch.testing.assert_close(deviator, deviator.transpose(-1, -2))

    def test_dev_symm_removes_a_spherical_gradient(self) -> None:
        grad = 2.5 * torch.eye(3, dtype=DTYPE).expand(4, 3, 3)
        torch.testing.assert_close(dev_symm(grad), torch.zeros_like(grad))

    def test_dev_symm_keeps_a_traceless_symmetric_gradient(self) -> None:
        grad = torch.tensor(
            [[[1.0, 2.0, 0.0], [2.0, -3.0, 0.0], [0.0, 0.0, 2.0]]],
            dtype=DTYPE,
        )
        torch.testing.assert_close(dev_symm(grad), grad)

    def test_dev_two_symm_of_a_known_gradient(self) -> None:
        # grad = [[1, 2, 0], [0, 4, 0], [0, 0, 7]]: tr = 12, 2/3 tr = 8.
        grad = torch.tensor(
            [[[1.0, 2.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 7.0]]],
            dtype=DTYPE,
        )
        expected = torch.tensor(
            [[[-6.0, 2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 6.0]]],
            dtype=DTYPE,
        )
        torch.testing.assert_close(dev_two_symm(grad), expected)

    @pytest.mark.parametrize("batch", [(), (6,), (2, 3)])
    def test_dev_two_symm_is_twice_dev_symm(
        self, batch: tuple[int, ...]
    ) -> None:
        grad = _random(*batch, seed=3)
        torch.testing.assert_close(
            dev_two_symm(grad),
            2.0 * dev_symm(grad.reshape(-1, 3, 3)).reshape(grad.shape),
        )

    def test_double_dot_is_the_sum_of_entrywise_products(self) -> None:
        left = torch.arange(9, dtype=DTYPE).reshape(1, 3, 3)
        right = torch.ones(1, 3, 3, dtype=DTYPE) * 2.0
        torch.testing.assert_close(
            double_dot(left, right), torch.tensor([72.0], dtype=DTYPE)
        )

    def test_double_dot_with_the_identity_is_the_trace(self) -> None:
        tensor = _random(5, seed=4)
        eye = torch.eye(3, dtype=DTYPE).expand_as(tensor)
        torch.testing.assert_close(double_dot(tensor, eye), _trace(tensor))

    def test_double_dot_of_symmetric_and_skew_parts_vanishes(self) -> None:
        grad = _random(8, seed=5)
        torch.testing.assert_close(
            double_dot(symm(grad), skew(grad)),
            torch.zeros(8, dtype=DTYPE),
            atol=1e-12,
            rtol=0,
        )

    def test_mag_sqr_is_the_squared_frobenius_norm(self) -> None:
        tensor = _random(6, seed=6)
        torch.testing.assert_close(
            mag_sqr(tensor), torch.linalg.matrix_norm(tensor) ** 2
        )

    def test_mag_sqr_preserves_batch_shape(self) -> None:
        assert mag_sqr(_random(2, 4)).shape == (2, 4)

    @pytest.mark.gpu
    def test_closure_algebra_matches_cuda(self) -> None:
        def run(grad: Tensor) -> Tensor:
            return torch.stack(
                [
                    mag_sqr(dev_symm(grad)),
                    double_dot(dev_two_symm(grad), skew(grad) + symm(grad)),
                ]
            )

        assert_matches_cuda(run, _random(6, seed=7))
