"""Face interpolation schemes and their owner weights."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.fields import linear_scalar_field, uniform_patches
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import ZeroGradientBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.interpolate.surface import owner_weight, surface_interpolate
from gridfoam.meta.enums import DivScheme
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless, dimVelocity


def _upwind(grid: AxisProjectedGrid, sign: float) -> Tensor:
    field = linear_scalar_field(grid)
    flux = FaceField.filled(grid, dimless, sign, name=field_name("phi"))
    return surface_interpolate(field, DivScheme.GAUSS_UPWIND, phi=flux).single


def _linear_face_x(grid: AxisProjectedGrid) -> Tensor:
    field = linear_scalar_field(grid)
    return surface_interpolate(field, DivScheme.GAUSS_LINEAR).single


class TestErrorHandling:
    """Limiters and upwind schemes that reject their arguments."""

    def test_limited_linear_coefficient_above_one_raises(self) -> None:
        grid = make_grid()
        field = linear_scalar_field(grid)
        flux = torch.ones(grid.internal.num_single_faces, dtype=grid.dtype)
        with pytest.raises(ValueError, match="limitedLinear"):
            owner_weight(field, flux, DivScheme.GAUSS_LIMITED_LINEAR, coeff=1.5)

    def test_vector_limiter_on_scalar_field_raises(self) -> None:
        grid = make_grid()
        field = linear_scalar_field(grid)
        flux = FaceField.filled(grid, dimless, 1.0, name=field_name("phi"))
        with pytest.raises(ValueError, match="vector field"):
            surface_interpolate(field, DivScheme.GAUSS_VAN_LEER_V, phi=flux)

    def test_upwind_without_scalar_flux_raises(self) -> None:
        grid = make_grid()
        field = linear_scalar_field(grid)
        with pytest.raises(ValueError, match="face flux"):
            surface_interpolate(field, DivScheme.GAUSS_UPWIND)
        vector = FaceField.zeros(
            grid, dimVelocity, (3,), name=field_name("phi")
        )
        with pytest.raises(ValueError, match="scalar"):
            surface_interpolate(field, DivScheme.GAUSS_UPWIND, phi=vector)


class TestNumerics:
    """Upwind donor cells and linear face values of ``x``."""

    def test_scalar_limiter_on_vectors_uses_squared_magnitude(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        grid = cartesian_grid
        patches = uniform_patches(grid, ZeroGradientBC())
        vectors = grid.cell_centers
        magnitude_squared = vectors.square().sum(dim=1)
        flux = torch.ones(grid.internal.num_single_faces, dtype=grid.dtype)

        def weights(data: Tensor) -> Tensor:
            field = CellField(grid, data, dimless).with_boundary_conditions(
                patches
            )
            return owner_weight(
                correct_boundary(field), flux, DivScheme.GAUSS_VAN_LEER
            )

        torch.testing.assert_close(weights(vectors), weights(magnitude_squared))

    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_upwind_selects_the_donor_cell(
        self, cartesian_grid: AxisProjectedGrid, sign: float
    ) -> None:
        grid = cartesian_grid
        field = linear_scalar_field(grid)
        internal = grid.internal
        donor_cells = internal.owner_s if sign > 0.0 else internal.neighbour_s
        torch.testing.assert_close(_upwind(grid, sign), field.data[donor_cells])

    def test_linear_interpolation_of_x_is_face_center_x(self) -> None:
        grid = make_grid()
        expected = grid.face_centers[grid.internal.single_idx, 0]
        torch.testing.assert_close(_linear_face_x(grid), expected)

    @pytest.mark.gpu
    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_upwind_matches_cuda(
        self, cartesian_grid: AxisProjectedGrid, sign: float
    ) -> None:
        assert_matches_cuda(_upwind, cartesian_grid, sign)

    @pytest.mark.gpu
    def test_linear_interpolation_matches_cuda(self) -> None:
        assert_matches_cuda(_linear_face_x, make_grid())
