"""Gauss divergence of a linear velocity and of a closed area flux."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.fields import interior_mask, linear_scalar_field
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.operators.div import div, gauss_div, implicit_div
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import BoundaryKind, DivScheme, FaceSide
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless, dimVelocity


def _unit_velocity(grid: AxisProjectedGrid) -> CellField:
    data = torch.zeros(grid.num_cells, 3, dtype=grid.dtype, device=grid.device)
    data[:, 0] = 1.0
    field = CellField(grid, data, dimVelocity, name=field_name("U"))
    value = torch.tensor([1.0, 0.0, 0.0], dtype=grid.dtype, device=grid.device)
    patches: dict[PatchName, DirichletBC | EmptyBC] = {}
    for name, blocks in grid.patches.items():
        if not blocks:
            continue
        if all(block.Sf.abs().sum() == 0 for block in blocks):
            patches[name] = EmptyBC()
        else:
            patches[name] = DirichletBC(value)
    return correct_boundary(field.with_boundary_conditions(patches))


def _geometric_flux(grid: AxisProjectedGrid) -> FaceField:
    """``(1, 0, 0) · Sf`` on every stored face."""
    return FaceField.from_faces(
        grid,
        dimless,
        single=grid.internal.Sf_s[:, 0],
        domain=grid.boundary_Sf(BoundaryKind.DOMAIN, FaceSide.OWNER)[:, 0],
        immersed_owner=grid.boundary_Sf(BoundaryKind.IMMERSED, FaceSide.OWNER)[
            :, 0
        ],
        immersed_neighbour=grid.boundary_Sf(
            BoundaryKind.IMMERSED, FaceSide.NEIGHBOUR
        )[:, 0],
    )


def _linear_velocity(grid: AxisProjectedGrid) -> CellField:
    """``U = (x, 0, 0)`` with the same value at each boundary point."""
    data = torch.zeros(grid.num_cells, 3, dtype=grid.dtype, device=grid.device)
    data[:, 0] = grid.cell_centers[:, 0]
    field = CellField(grid, data, dimVelocity, name=field_name("U"))
    patches: dict[PatchName, DirichletBC | EmptyBC] = {}
    for name, blocks in grid.patches.items():
        if not blocks:
            continue
        if all(block.Sf.abs().sum() == 0 for block in blocks):
            patches[name] = EmptyBC()
            continue
        block = blocks[0]
        point = grid.cell_centers[block.adj_cells] + block.d_vec
        value = torch.zeros_like(point)
        value[:, 0] = point[:, 0]
        patches[name] = DirichletBC(value)
    return correct_boundary(field.with_boundary_conditions(patches))


def _constant_divergence(grid: AxisProjectedGrid, scheme: DivScheme) -> Tensor:
    return div(_unit_velocity(grid), scheme)


def _geometric_divergence(grid: AxisProjectedGrid) -> Tensor:
    return gauss_div(grid, _geometric_flux(grid))


def _interior_divergence(grid: AxisProjectedGrid, scheme: DivScheme) -> Tensor:
    return div(_linear_velocity(grid), scheme)[interior_mask(grid)]


def _upwind_diagonal(grid: AxisProjectedGrid) -> Tensor:
    matrix = implicit_div(
        _geometric_flux(grid),
        linear_scalar_field(grid),
        DivScheme.GAUSS_UPWIND,
    )
    return matrix.diag[interior_mask(grid)]


class TestErrorHandling:
    """Divergence contracts a vector, and the flux is a scalar."""

    def test_scalar_field_has_no_area_contraction(self) -> None:
        grid = make_grid()
        with pytest.raises(ValueError, match="last axis"):
            div(linear_scalar_field(grid), DivScheme.GAUSS_LINEAR)

    def test_flux_must_be_scalar(self) -> None:
        grid = make_grid()
        field = linear_scalar_field(grid)
        flux = FaceField.zeros(grid, dimVelocity, (3,), name=field_name("phi"))
        with pytest.raises(ValueError, match="scalar"):
            implicit_div(flux, field, DivScheme.GAUSS_UPWIND)
        with pytest.raises(ValueError, match="scalar"):
            div(field, DivScheme.GAUSS_UPWIND, phi=flux)


class TestNumerics:
    """Closed fluxes are divergence-free; a linear velocity is not."""

    @pytest.mark.parametrize(
        "scheme", [DivScheme.GAUSS_LINEAR, DivScheme.GAUSS_CUBIC]
    )
    def test_constant_velocity_is_divergence_free(
        self, scheme: DivScheme
    ) -> None:
        grid = make_grid()
        divergence = _constant_divergence(grid, scheme)
        torch.testing.assert_close(divergence, torch.zeros_like(divergence))

    def test_geometric_flux_is_divergence_free(
        self, cartesian_grid: AxisProjectedGrid
    ) -> None:
        divergence = _geometric_divergence(cartesian_grid)
        torch.testing.assert_close(divergence, torch.zeros_like(divergence))

    @pytest.mark.parametrize(
        "scheme", [DivScheme.GAUSS_LINEAR, DivScheme.GAUSS_CUBIC]
    )
    def test_linear_velocity_has_unit_divergence(
        self, scheme: DivScheme
    ) -> None:
        """Interior cells of the default box see ``dU_x/dx = 1``."""
        grid = make_grid()
        divergence = _interior_divergence(grid, scheme)
        torch.testing.assert_close(divergence, torch.ones_like(divergence))

    def test_upwind_diagonal_is_the_outflow_area(self) -> None:
        """A positive x flux puts ``dy dz = 0.025`` on the owner diagonal."""
        grid = make_grid()
        diagonal = _upwind_diagonal(grid)
        expected = torch.full_like(diagonal, 0.025)
        torch.testing.assert_close(diagonal, expected)

    @pytest.mark.gpu
    @pytest.mark.parametrize(
        "scheme", [DivScheme.GAUSS_LINEAR, DivScheme.GAUSS_CUBIC]
    )
    def test_linear_velocity_matches_cuda(self, scheme: DivScheme) -> None:
        assert_matches_cuda(_interior_divergence, make_grid(), scheme)

    @pytest.mark.gpu
    def test_upwind_diagonal_matches_cuda(self) -> None:
        assert_matches_cuda(_upwind_diagonal, make_grid())
