"""Geometry of one domain patch block."""

from __future__ import annotations

import torch
from tests.helpers.grids import make_grid

from gridfoam.meta.enums import DomainBoundaryPatch


class TestNumerics:
    def test_x_minus_face_centres_lie_on_x_zero(self) -> None:
        grid = make_grid()
        (patch,) = grid.patches[DomainBoundaryPatch.X_MINUS]
        centres = patch.face_centers(grid.cell_centers)
        assert centres.shape == (patch.idx.numel(), 3)
        torch.testing.assert_close(
            centres[:, 0], torch.zeros_like(centres[:, 0])
        )
