"""Courant number and the ``setDeltaT`` step update."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import immersed_plane_grid, make_grid
from torch import Tensor

from gridfoam.algorithm.support.courant import courant_number, next_delta_t
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.meta.enums import BoundaryKind, FaceSide
from gridfoam.utils.dimensions import dimVolumetricFlux


def _uniform_flux(
    grid: AxisProjectedGrid, velocity: tuple[float, float, float]
) -> FaceField:
    """Flux ``Sf & U`` of a uniform velocity on every face."""
    u = torch.tensor(velocity, dtype=grid.dtype, device=grid.device)
    domain_sf = grid.boundary_Sf(BoundaryKind.DOMAIN, FaceSide.OWNER)
    return replace(
        FaceField.zeros(grid, dimVolumetricFlux),
        single=grid.internal.Sf_s @ u,
        domain=domain_sf @ u,
    )


class TestNumerics:
    @pytest.mark.parametrize(
        ("velocity", "dt", "expected"),
        [
            ((1.0, 0.0, 0.0), 0.1, 0.4),
            ((1.0, 0.0, 0.0), 0.03, 0.12),
            ((0.0, -2.0, 0.0), 0.05, 0.4),
            ((1.0, 1.0, 0.0), 0.1, 0.8),
            ((0.0, 0.0, 0.0), 0.1, 0.0),
        ],
    )
    def test_uniform_velocity_gives_analytical_courant(
        self,
        velocity: tuple[float, float, float],
        dt: float,
        expected: float,
    ) -> None:
        """``Co = 0.5 dt / V sum |phi_f|``, i.e. ``dt sum_i |U_i| / h``.

        The unit cube has ``h = 0.25`` in x and y, so every cell has
        ``Co = 4 dt (|U_x| + |U_y|)``; the cases cover linearity in ``dt``.
        """
        result = courant_number(_uniform_flux(make_grid(), velocity), dt)
        assert result.maximum == pytest.approx(expected)
        assert result.mean == pytest.approx(expected)

    def test_one_internal_face_flux_counts_for_both_cells(self) -> None:
        grid = make_grid()
        phi = FaceField.zeros(grid, dimVolumetricFlux)
        first = int(grid.internal.owner_s[0])
        second = int(grid.internal.neighbour_s[0])
        single = phi.single.clone()
        single[0] = -0.05
        phi = replace(phi, single=single)
        result = courant_number(phi, 1.0)
        volume = float(grid.cell_volumes[first])
        assert first != second
        assert result.maximum == pytest.approx(0.5 * 0.05 / volume)
        total = float(grid.cell_volumes.sum())
        assert result.mean == pytest.approx(0.5 * 0.1 / total)

    def test_immersed_face_counts_for_both_cells(self, tmp_path: Path) -> None:
        grid = immersed_plane_grid(tmp_path, 8, 0.0)
        phi = FaceField.zeros(grid, dimVolumetricFlux)
        phi = replace(
            phi,
            immersed_owner=torch.tensor([1.0, 2.0], dtype=grid.dtype),
            immersed_neighbour=torch.tensor([-1.0, -2.0], dtype=grid.dtype),
        )
        summed = torch.zeros(grid.num_cells, dtype=grid.dtype)
        summed[2], summed[3], summed[4] = 1.0, 3.0, 2.0
        result = courant_number(phi, 0.2)
        expected_max = float((0.1 * summed / grid.cell_volumes).max())
        expected_mean = float(0.1 * summed.sum() / grid.cell_volumes.sum())
        assert result.maximum == pytest.approx(expected_max)
        assert result.mean == pytest.approx(expected_mean)

    @pytest.mark.parametrize(
        ("courant", "max_co", "factor"),
        [
            (0.5, 1.0, 1.2),
            (2.0, 1.0, 0.5),
            (1.0, 1.0, 1.0),
            (0.95, 1.0, 1.0 / 0.95),
            (0.8, 1.0, 1.125),
            (0.0, 0.5, 1.2),
            (4.0, 0.5, 0.125),
        ],
    )
    def test_next_delta_t_tracks_max_courant(
        self, courant: float, max_co: float, factor: float
    ) -> None:
        """Shrink to ``maxCo / Co`` at once; grow by ``min(1 + 0.1 f, 1.2)``.

        ``f = maxCo / Co``: ``Co = 0.8`` gives ``1 + 0.125``, ``Co = 0.95``
        is not damped because ``1 / 0.95 < 1 + 0.1 / 0.95``, and ``Co = 0``
        is capped at 1.2.
        """
        assert next_delta_t(0.01, courant, max_co) == pytest.approx(
            0.01 * factor
        )

    @pytest.mark.parametrize(
        ("max_delta_t", "expected"), [(0.011, 0.011), (1.0, 0.012)]
    )
    def test_max_delta_t_caps_the_next_step(
        self, max_delta_t: float, expected: float
    ) -> None:
        step = next_delta_t(0.01, 0.1, 1.0, max_delta_t=max_delta_t)
        assert step == pytest.approx(expected)


class TestErrorHandling:
    def test_vector_flux_is_rejected(self) -> None:
        grid = make_grid()
        phi = FaceField.zeros(grid, dimVolumetricFlux, component_shape=(3,))
        with pytest.raises(ValueError, match="scalar flux"):
            courant_number(phi, 0.1)

    @pytest.mark.parametrize("dt", [0.0, -0.1, math.inf, math.nan])
    def test_non_positive_or_non_finite_time_step_is_rejected(
        self, dt: float
    ) -> None:
        phi = _uniform_flux(make_grid(), (1.0, 0.0, 0.0))
        with pytest.raises(ValueError, match="finite positive"):
            courant_number(phi, dt)


def _courant(grid: AxisProjectedGrid) -> Tensor:
    result = courant_number(_uniform_flux(grid, (1.0, 0.5, 0.0)), 0.1)
    return torch.tensor([result.maximum, result.mean], dtype=grid.dtype)


@pytest.mark.gpu
def test_courant_matches_cuda() -> None:
    assert_matches_cuda(_courant, make_grid())
