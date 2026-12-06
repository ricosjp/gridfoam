"""Area flux of a cell velocity."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.fields import uniform_velocity
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.operators.flux import flux
from gridfoam.meta.enums import BoundaryKind, FaceSide
from gridfoam.meta.field_names import PHI, field_name
from gridfoam.utils.dimensions import dimless


def _internal_flux(grid: AxisProjectedGrid) -> Tensor:
    return flux(uniform_velocity(grid, (1.0, 0.0, 0.0))).single


class TestErrorHandling:
    """``fvc::flux`` is defined for a vector of length 3."""

    def test_scalar_velocity_raises(self) -> None:
        grid = make_grid()
        field = CellField.zeros(grid, dimless, name=field_name("U"))
        with pytest.raises(ValueError, match="component shape"):
            flux(field)


class TestNumerics:
    """A unit velocity produces the face area's x component."""

    def test_unit_velocity_flux_is_face_area_x_component(self) -> None:
        grid = make_grid()
        phi = flux(uniform_velocity(grid, (1.0, 0.0, 0.0)))
        assert phi.name == PHI
        torch.testing.assert_close(phi.single, grid.internal.Sf_s[:, 0])
        domain = grid.boundary_Sf(BoundaryKind.DOMAIN, FaceSide.OWNER)
        torch.testing.assert_close(phi.domain, domain[:, 0])

    @pytest.mark.gpu
    def test_internal_flux_matches_cuda(self) -> None:
        assert_matches_cuda(_internal_flux, make_grid())
