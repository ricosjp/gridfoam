"""Surface-normal gradient of a linear field and of a constant."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.fields import linear_scalar_field
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.operators.sn_grad import sn_grad
from gridfoam.meta.enums import SnGradScheme

_SCHEMES = tuple(SnGradScheme)


def _normal_gradient(grid: AxisProjectedGrid, scheme: SnGradScheme) -> Tensor:
    return sn_grad(linear_scalar_field(grid), scheme, coeff=1.0).single


def _constant_gradient(grid: AxisProjectedGrid, scheme: SnGradScheme) -> Tensor:
    return sn_grad(
        linear_scalar_field(grid, slope=0.0), scheme, coeff=1.0
    ).single


class TestErrorHandling:
    """The limited scheme rejects a coefficient outside ``[0, 1]``."""

    @pytest.mark.parametrize("coeff", [-0.1, 1.5])
    def test_limited_coefficient_outside_unit_interval_raises(
        self, coeff: float
    ) -> None:
        grid = make_grid()
        with pytest.raises(ValueError, match="limited snGrad"):
            sn_grad(
                linear_scalar_field(grid), SnGradScheme.LIMITED, coeff=coeff
            )


class TestNumerics:
    """``snGrad(x)`` is the face-normal x component on an orthogonal mesh."""

    @pytest.mark.parametrize("scheme", _SCHEMES)
    def test_linear_field_matches_the_unit_normal(
        self, scheme: SnGradScheme
    ) -> None:
        grid = make_grid()
        normal = grid.internal.Sf_s[:, 0] / grid.internal.mag_Sf_s
        torch.testing.assert_close(_normal_gradient(grid, scheme), normal)

    @pytest.mark.parametrize(
        "scheme", [SnGradScheme.ORTHOGONAL, SnGradScheme.UNCORRECTED]
    )
    def test_constant_field_has_zero_gradient(
        self, cartesian_grid: AxisProjectedGrid, scheme: SnGradScheme
    ) -> None:
        values = _constant_gradient(cartesian_grid, scheme)
        torch.testing.assert_close(values, torch.zeros_like(values))

    @pytest.mark.gpu
    @pytest.mark.parametrize("scheme", _SCHEMES)
    def test_linear_field_matches_cuda(self, scheme: SnGradScheme) -> None:
        assert_matches_cuda(_normal_gradient, make_grid(), scheme)

    @pytest.mark.gpu
    @pytest.mark.parametrize(
        "scheme", [SnGradScheme.ORTHOGONAL, SnGradScheme.UNCORRECTED]
    )
    def test_constant_field_matches_cuda(
        self, cartesian_grid: AxisProjectedGrid, scheme: SnGradScheme
    ) -> None:
        assert_matches_cuda(_constant_gradient, cartesian_grid, scheme)
