"""LES filter width from the cell volume."""

from __future__ import annotations

import pytest
import torch

from gridfoam.physics.turbulence.delta import cube_root_vol_delta

DTYPE = torch.float64


class TestNumerics:
    @pytest.mark.parametrize("coeff", [1.0, 0.5])
    def test_cube_root_vol_delta_scales_the_cube_root_of_the_volume(
        self, coeff: float
    ) -> None:
        volumes = torch.tensor([1.0, 8.0, 27.0], dtype=DTYPE)
        torch.testing.assert_close(
            cube_root_vol_delta(volumes, coeff),
            coeff * torch.tensor([1.0, 2.0, 3.0], dtype=DTYPE),
        )
