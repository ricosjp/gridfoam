"""Laplacian of a linear field and of a quadratic profile."""

from __future__ import annotations

import math

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.fields import interior_mask, linear_scalar_field
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.operators.laplacian import fvc_laplacian, laplacian
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import LaplacianScheme
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless

_LINEAR = tuple(
    scheme for scheme in LaplacianScheme if not scheme.is_harmonic()
)


def _interior_laplacian(
    grid: AxisProjectedGrid, scheme: LaplacianScheme
) -> Tensor:
    return fvc_laplacian(linear_scalar_field(grid), scheme)[interior_mask(grid)]


def _quadratic_field(grid: AxisProjectedGrid) -> CellField:
    """``x^2`` with the boundary-point value on each domain patch."""
    data = grid.cell_centers[:, 0] ** 2
    field = CellField(grid, data, dimless, name=field_name("T"))
    patches: dict[PatchName, DirichletBC | EmptyBC] = {}
    for name, blocks in grid.patches.items():
        if not blocks:
            continue
        if all(block.Sf.abs().sum() == 0 for block in blocks):
            patches[name] = EmptyBC()
            continue
        block = blocks[0]
        point = grid.cell_centers[block.adj_cells] + block.d_vec
        patches[name] = DirichletBC(point[:, 0] ** 2)
    return correct_boundary(field.with_boundary_conditions(patches))


def _quadratic_laplacian(
    grid: AxisProjectedGrid, scheme: LaplacianScheme
) -> Tensor:
    return fvc_laplacian(_quadratic_field(grid), scheme)[interior_mask(grid)]


class TestErrorHandling:
    """Diffusivity rank and finiteness."""

    @pytest.mark.parametrize("gamma", [math.nan, math.inf, -math.inf])
    def test_nonfinite_diffusivity(self, gamma: float) -> None:
        grid = make_grid()
        with pytest.raises(ValueError, match="finite"):
            laplacian(gamma, linear_scalar_field(grid))

    def test_vector_diffusivity_is_rejected(self) -> None:
        grid = make_grid()
        gamma = linear_scalar_field(grid).with_data(
            torch.zeros(grid.num_cells, 3, dtype=grid.dtype, device=grid.device)
        )
        with pytest.raises(ValueError, match="scalar"):
            laplacian(gamma, linear_scalar_field(grid))

    def test_nonfinite_field_diffusivity(self) -> None:
        grid = make_grid()
        gamma = linear_scalar_field(grid)
        data = torch.ones(grid.num_cells, dtype=grid.dtype, device=grid.device)
        data[0] = math.nan
        gamma = correct_boundary(gamma.with_data(data))
        with pytest.raises(ValueError, match="finite"):
            laplacian(gamma, linear_scalar_field(grid))


class TestNumerics:
    """A linear field is harmonic; ``x^2`` has Laplacian ``2``."""

    @pytest.mark.parametrize("scheme", _LINEAR)
    def test_linear_field_is_harmonic(self, scheme: LaplacianScheme) -> None:
        grid = make_grid()
        values = _interior_laplacian(grid, scheme)
        torch.testing.assert_close(values, torch.zeros_like(values))

    @pytest.mark.parametrize("scheme", _LINEAR)
    def test_constant_field_is_harmonic(self, scheme: LaplacianScheme) -> None:
        grid = make_grid()
        values = fvc_laplacian(linear_scalar_field(grid, slope=0.0), scheme)
        torch.testing.assert_close(values, torch.zeros_like(values))

    def test_harmonic_and_linear_agree_for_a_constant(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        field = linear_scalar_field(cartesian_grid)
        linear = laplacian(1.0, field, LaplacianScheme.GAUSS_LINEAR_CORRECTED)
        harmonic = laplacian(
            1.0, field, LaplacianScheme.GAUSS_HARMONIC_CORRECTED
        )
        torch.testing.assert_close(linear.diag, harmonic.diag)
        torch.testing.assert_close(linear.upper, harmonic.upper)

    @pytest.mark.parametrize("scheme", _LINEAR)
    def test_quadratic_profile_has_laplacian_two(
        self, scheme: LaplacianScheme
    ) -> None:
        """Interior cells of the orthogonal box recover ``d2(x^2)/dx2 = 2``."""
        grid = make_grid()
        values = _quadratic_laplacian(grid, scheme)
        torch.testing.assert_close(values, torch.full_like(values, 2.0))

    @pytest.mark.gpu
    @pytest.mark.parametrize("scheme", _LINEAR)
    def test_quadratic_profile_matches_cuda(
        self, scheme: LaplacianScheme
    ) -> None:
        assert_matches_cuda(_quadratic_laplacian, make_grid(), scheme)
