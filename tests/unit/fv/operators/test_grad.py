"""Cell gradients of a linear field and of a constant."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.fields import (
    interior_mask,
    linear_scalar_field,
    uniform_patches,
)
from tests.helpers.grids import immersed_plane_grid, make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import ZeroGradientBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.operators.grad import grad, make_gradient
from gridfoam.meta.enums import GradScheme

_EXACT = (
    (GradScheme.LEAST_SQUARES, 1.0, GradScheme.GAUSS_LINEAR),
    (GradScheme.CELL_LIMITED, 1.0, GradScheme.LEAST_SQUARES),
)


def _gradient(
    grid: AxisProjectedGrid,
    scheme: GradScheme,
    coeff: float,
    base: GradScheme,
    *,
    slope: float,
) -> Tensor:
    return grad(
        linear_scalar_field(grid, slope=slope),
        scheme,
        coeff=coeff,
        base=base,
    )


def _interior(
    grid: AxisProjectedGrid,
    scheme: GradScheme,
    coeff: float,
    base: GradScheme,
) -> Tensor:
    return _gradient(grid, scheme, coeff, base, slope=1.0)[interior_mask(grid)]


class TestErrorHandling:
    """Limiter coefficients and schemes the factory does not build."""

    @pytest.mark.parametrize("coeff", [-0.1, 1.1])
    def test_cell_limited_coefficient_outside_unit_interval_raises(
        self, coeff: float
    ) -> None:
        with pytest.raises(ValueError, match="cellLimited coefficient"):
            make_gradient(GradScheme.CELL_LIMITED, coeff=coeff)

    def test_cell_limited_wrapping_itself_raises(self) -> None:
        with pytest.raises(ValueError, match="wraps"):
            make_gradient(GradScheme.CELL_LIMITED, base=GradScheme.CELL_LIMITED)

    @pytest.mark.untyped_input
    def test_unknown_scheme_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown gradient scheme"):
            make_gradient(cast(GradScheme, "missing"))


class TestNumerics:
    """``grad(x) = (1, 0, 0)`` inside the mesh and ``grad(constant) = 0``."""

    @pytest.mark.parametrize(("scheme", "coeff", "base"), _EXACT)
    def test_linear_field_gradient_is_exact_on_interior_cells(
        self,
        cartesian_grid: AxisProjectedGrid,
        scheme: GradScheme,
        coeff: float,
        base: GradScheme,
    ) -> None:
        gradient = _interior(cartesian_grid, scheme, coeff, base)
        expected = torch.zeros_like(gradient)
        expected[:, 0] = 1.0
        torch.testing.assert_close(gradient, expected)

    @pytest.mark.parametrize(("scheme", "coeff", "base"), _EXACT)
    def test_constant_field_has_zero_gradient(
        self,
        cartesian_grid: AxisProjectedGrid,
        scheme: GradScheme,
        coeff: float,
        base: GradScheme,
    ) -> None:
        gradient = _gradient(cartesian_grid, scheme, coeff, base, slope=0.0)
        torch.testing.assert_close(gradient, torch.zeros_like(gradient))

    def test_least_squares_weights_a_wall_at_half_cell_distance(
        self, tmp_path: Path
    ) -> None:
        # One immersed face passes through a cell center. Its zero-length
        # displacement must contribute nothing to the least-squares system.
        grid = immersed_plane_grid(tmp_path, n=8, theta=0.0)
        field = linear_scalar_field(grid).with_boundary_conditions(
            uniform_patches(grid, ZeroGradientBC())
        )
        gradient = grad(correct_boundary(field), GradScheme.LEAST_SQUARES)
        assert bool(torch.isfinite(gradient).all())

        # At the inlet the wall slope is zero (weight 1), and the adjacent
        # cell gives slope 1 (weight 1/2). The weighted slope is 1/3.
        inlet = grid.cell_centers[:, 0].argmin()
        expected = gradient.new_tensor([1.0 / 3.0, 0.0, 0.0])
        torch.testing.assert_close(gradient[inlet], expected)

    def test_gauss_linear_is_exact_on_uniform_mesh(self) -> None:
        """Gauss linear is not exact at hanging faces, so no refined grid."""
        grid = make_grid()
        gradient = grad(linear_scalar_field(grid))[interior_mask(grid)]
        expected = torch.zeros_like(gradient)
        expected[:, 0] = 1.0
        torch.testing.assert_close(gradient, expected)
        constant = grad(linear_scalar_field(grid, slope=0.0))
        torch.testing.assert_close(constant, torch.zeros_like(constant))

    @pytest.mark.gpu
    @pytest.mark.parametrize(("scheme", "coeff", "base"), _EXACT)
    def test_linear_field_matches_cuda(
        self,
        cartesian_grid: AxisProjectedGrid,
        scheme: GradScheme,
        coeff: float,
        base: GradScheme,
    ) -> None:
        assert_matches_cuda(_interior, cartesian_grid, scheme, coeff, base)

    @pytest.mark.gpu
    def test_gauss_linear_matches_cuda(self) -> None:
        def _gauss(grid: AxisProjectedGrid) -> Tensor:
            return grad(linear_scalar_field(grid))[interior_mask(grid)]

        assert_matches_cuda(_gauss, make_grid())
