"""Continuity errors are ``dt`` times the volume mean of ``div(phi)``."""

from __future__ import annotations

import pytest
import torch

from gridfoam.core.fields import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.operators.div import gauss_div
from gridfoam.post.diagnostics.continuity import compute_continuity_error
from gridfoam.utils.dimensions import dimVolumetricFlux


def test_compute_continuity_error_matches_volume_weighted_div(
    small_axis_projected_grid: AxisProjectedGrid,
) -> None:
    """Local and global errors are the absolute and signed volume means."""
    grid = small_axis_projected_grid
    phi = FaceField.zeros(grid, dimVolumetricFlux)
    phi.single.fill_(0.01)
    phi.domain.fill_(0.01)
    delta_t = 0.05

    divergence = gauss_div(grid, phi)
    volumes = grid.cell_volumes
    total_volume = torch.sum(volumes)
    expected_local = (
        delta_t * torch.sum(torch.abs(divergence) * volumes) / total_volume
    ).item()
    expected_global = (
        delta_t * torch.sum(divergence * volumes) / total_volume
    ).item()

    local_error, global_error = compute_continuity_error(phi, delta_t)
    assert local_error == pytest.approx(expected_local)
    assert global_error == pytest.approx(expected_global)


def test_compute_continuity_error_zero_flux_is_zero(
    small_axis_projected_grid: AxisProjectedGrid,
) -> None:
    """Zero face flux gives exactly zero local and global error."""
    grid = small_axis_projected_grid
    phi = FaceField.zeros(grid, dimVolumetricFlux)
    local_error, global_error = compute_continuity_error(phi, 1.0)
    assert local_error == 0.0
    assert global_error == 0.0
