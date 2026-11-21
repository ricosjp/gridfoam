"""Continuity errors of a volumetric flux."""

from __future__ import annotations

import math

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid

from gridfoam.core.fields import FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.enums import BoundaryKind
from gridfoam.post.diagnostics.continuity import compute_continuity_error
from gridfoam.utils.dimensions import dimVelocity, dimVolumetricFlux


def _imbalanced_flux(grid: IGrid, value: float) -> FaceField:
    """Flux that is ``value`` on every domain face and zero elsewhere."""
    size = grid.boundary_side_size(BoundaryKind.DOMAIN)
    return FaceField.from_faces(
        grid,
        dimVolumetricFlux,
        domain=torch.full((size,), value, dtype=grid.dtype, device=grid.device),
    )


class TestErrorHandling:
    """Only scalar fluxes and positive finite steps are accepted."""

    @pytest.mark.parametrize(
        "delta_t",
        [0.0, -1.0, math.inf, math.nan],
        ids=["zero", "negative", "inf", "nan"],
    )
    def test_invalid_time_step(self, delta_t: float) -> None:
        phi = FaceField.zeros(make_grid(), dimVolumetricFlux)
        with pytest.raises(ValueError, match="deltaT"):
            compute_continuity_error(phi, delta_t)

    def test_vector_flux_is_rejected(self) -> None:
        phi = FaceField.zeros(make_grid(), dimVelocity, (3,))
        with pytest.raises(ValueError, match="scalar"):
            compute_continuity_error(phi, 1.0)


class TestNumerics:
    """Errors are ``dt`` times volume means of ``div(phi)``."""

    def test_zero_flux_has_no_error(self) -> None:
        phi = FaceField.zeros(make_grid(), dimVolumetricFlux)
        assert compute_continuity_error(phi, 1.0) == (0.0, 0.0)

    @pytest.mark.parametrize("sign", [1.0, -1.0], ids=["source", "sink"])
    @pytest.mark.parametrize("delta_t", [0.1, 2.0])
    def test_uniform_boundary_imbalance(
        self, sign: float, delta_t: float
    ) -> None:
        grid = make_grid()
        phi = _imbalanced_flux(grid, 0.5 * sign)
        n_faces = grid.boundary_side_size(BoundaryKind.DOMAIN)
        total = float(grid.cell_volumes.sum())
        expected = delta_t * 0.5 * sign * n_faces / total
        local, global_error = compute_continuity_error(phi, delta_t)
        assert global_error == pytest.approx(expected)
        assert local == pytest.approx(abs(expected))

    def test_opposite_imbalances_cancel_globally_not_locally(self) -> None:
        grid = make_grid()
        domain = _imbalanced_flux(grid, 1.0).domain
        half = domain.numel() // 2
        signed = torch.cat([domain[:half], -domain[half:]])
        phi = FaceField.from_faces(grid, dimVolumetricFlux, domain=signed)
        local, global_error = compute_continuity_error(phi, 1.0)
        assert global_error == pytest.approx(0.0, abs=1e-12)
        assert local > 0.0

    def test_error_scales_linearly_with_time_step(self) -> None:
        phi = _imbalanced_flux(make_grid(), 1.0)
        one = compute_continuity_error(phi, 1.0)
        three = compute_continuity_error(phi, 3.0)
        assert three == pytest.approx(tuple(3.0 * value for value in one))

    def test_internal_flux_conserves_mass(self) -> None:
        grid = make_grid()
        zeros = FaceField.zeros(grid, dimVolumetricFlux)
        phi = FaceField.from_faces(
            grid, dimVolumetricFlux, single=torch.full_like(zeros.single, 0.25)
        )
        _, global_error = compute_continuity_error(phi, 1.0)
        assert global_error == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.gpu
    def test_matches_cuda(self) -> None:
        def run(grid: IGrid) -> torch.Tensor:
            phi = _imbalanced_flux(grid, 0.3)
            return torch.tensor(compute_continuity_error(phi, 0.2))

        assert_matches_cuda(run, make_grid())
