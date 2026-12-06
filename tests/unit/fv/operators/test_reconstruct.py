"""Reconstruction of a cell velocity from its face flux."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.fields import uniform_velocity
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.operators.flux import flux
from gridfoam.fv.operators.reconstruct import reconstruct
from gridfoam.utils.dimensions import dimVelocity


def _recovered(grid: AxisProjectedGrid) -> Tensor:
    return reconstruct(flux(uniform_velocity(grid, (1.0, 0.0, 0.0))))


class TestErrorHandling:
    """Reconstruction reads a scalar flux."""

    def test_vector_flux_raises(self) -> None:
        grid = make_grid()
        phi = FaceField.zeros(grid, dimVelocity, (3,))
        with pytest.raises(ValueError, match="scalar face flux"):
            reconstruct(phi)


class TestNumerics:
    """The flux of a unit velocity reconstructs that velocity."""

    def test_constant_velocity_is_recovered(self) -> None:
        grid = make_grid()
        recovered = _recovered(grid)
        expected = torch.zeros_like(recovered)
        expected[:, 0] = 1.0
        torch.testing.assert_close(recovered, expected)

    @pytest.mark.gpu
    def test_constant_velocity_matches_cuda(self) -> None:
        assert_matches_cuda(_recovered, make_grid())
