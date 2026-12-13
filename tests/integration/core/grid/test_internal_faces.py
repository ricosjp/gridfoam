"""Internal-face geometry across a periodic seam and its use by operators.

Fluxel wraps a periodic axis by joining the last and first cells.  Their
centers lie a domain length apart, so ``InternalFaces`` shifts the
neighbour to its image one length on.  The geometry test checks the
spacing, weights and shift directly; the order tests check that the
gradient and Laplacian operators built on that geometry stay second order
through the seam, which needs the ``fv`` package as well.
"""

from __future__ import annotations

import math

import fluxel
import pytest
import torch

from gridfoam.boundary.conditions.basic import EmptyBC, ZeroGradientBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.operators.grad import grad
from gridfoam.fv.operators.laplacian import laplacian
from gridfoam.meta.enums import DomainBoundaryPatch, GradScheme, LaplacianScheme
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless

_EMPTY = (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS)
_PHASE = 0.3


def _grid(cells: int) -> AxisProjectedGrid:
    """Unit square periodic in ``x``."""
    manager = fluxel.FluxelManager(
        fluxel.BoundingBox((0.0, 0.0, 0.0), (1.0, 1.0, 0.1)),
        (cells, 4, 1),
        0,
        periodic=(True, False, False),
    )
    grid = AxisProjectedGrid.create(
        manager.build_axis_projected_mesh(None, 0, []),
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    return grid.with_empty_patches(_EMPTY)


def _wave(grid: AxisProjectedGrid) -> CellField:
    """``cos(2 pi (x - 0.3))``, not symmetric about the seam."""
    patches = {
        patch: EmptyBC() if patch in _EMPTY else ZeroGradientBC()
        for patch in grid.patches
    }
    data = torch.cos(2.0 * math.pi * (grid.cell_centers[:, 0] - _PHASE))
    return correct_boundary(
        CellField(
            grid, data, dimless, name=field_name("q")
        ).with_boundary_conditions(patches)
    )


def _laplacian_error(cells: int) -> float:
    grid = _grid(cells)
    field = _wave(grid)
    matrix = laplacian(1.0, field, LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL)
    value = (matrix.multiply(field.data) - matrix.source) / grid.cell_volumes
    exact = -((2.0 * math.pi) ** 2) * field.data
    return float((value - exact).abs().max())


def _gradient_error(cells: int, scheme: GradScheme) -> float:
    grid = _grid(cells)
    gradient = grad(_wave(grid), scheme)[:, 0]
    exact = (
        -2.0
        * math.pi
        * torch.sin(2.0 * math.pi * (grid.cell_centers[:, 0] - _PHASE))
    )
    return float((gradient - exact).abs().max())


class TestNumerics:
    """Seam geometry and second-order operators across it."""

    def test_seam_faces_have_interior_spacing_and_image_shift(self) -> None:
        internal = _grid(8).internal
        along_x = internal.delta_s[:, 0] != 0
        torch.testing.assert_close(
            internal.delta_coeffs_s[along_x],
            torch.full_like(internal.delta_coeffs_s[along_x], 8.0),
        )
        torch.testing.assert_close(
            internal.w_s, torch.full_like(internal.w_s, 0.5)
        )
        torch.testing.assert_close(
            internal.delta_s[along_x, 0],
            torch.full_like(internal.delta_s[along_x, 0], 1.0 / 8.0),
        )
        assert bool((internal.delta_s.norm(dim=1) > 0).all())
        assert math.isclose(
            float(internal.neighbour_shift_s[:, 0].max()), 1.0, rel_tol=1e-12
        )

    def test_laplacian_is_second_order_through_the_seam(self) -> None:
        coarse, fine = _laplacian_error(16), _laplacian_error(32)
        assert math.log2(coarse / fine) > 1.9

    @pytest.mark.parametrize(
        "scheme", [GradScheme.GAUSS_LINEAR, GradScheme.LEAST_SQUARES]
    )
    def test_gradient_is_second_order_through_the_seam(
        self, scheme: GradScheme
    ) -> None:
        coarse = _gradient_error(16, scheme)
        fine = _gradient_error(32, scheme)
        assert math.log2(coarse / fine) > 1.9

    def test_cylindrical_internal_faces_use_physical_normal_spacing(
        self,
    ) -> None:
        """Cylindrical r and theta faces keep finite weights and spacings."""
        manager = fluxel.FluxelManager(
            fluxel.Cylindrical(
                (0.0, 0.0, 0.0),
                0.5,
                1.0,
                0.0,
                2.0 * math.pi,
                0.0,
                0.1,
            ),
            (8, 16, 1),
            0,
            periodic=(False, True, False),
        )
        grid = AxisProjectedGrid.create(
            manager.build_axis_projected_mesh(None, 0, []),
            dtype=torch.float64,
            device=torch.device("cpu"),
        ).with_empty_patches(_EMPTY)
        internal = grid.internal
        assert bool(torch.isfinite(internal.delta_coeffs_s).all())
        assert bool(torch.isfinite(internal.w_s).all())
        assert bool((internal.delta_coeffs_s > 0).all())
        torch.testing.assert_close(
            internal.w_s, torch.full_like(internal.w_s, 0.5)
        )
