"""Pair agglomeration, Galerkin matrices and cached restriction maps."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg._agglomeration import CachedAgglomeration, build_levels
from gridfoam.linalg.ldu import LduSystem
from gridfoam.meta.config.fvsolution import GamgControls
from gridfoam.meta.enums import AgglomeratorType


def _matrix(grid: AxisProjectedGrid, *, skew: float = 0.0) -> FvMatrix:
    """Diagonally dominant five-point operator on ``grid``."""
    internal = grid.internal
    opts = {"dtype": grid.dtype, "device": grid.device}
    ones = torch.ones(internal.num_single_faces, **opts)
    degree = (
        torch.zeros(grid.num_cells, **opts)
        .index_add(0, internal.owner_s, ones)
        .index_add(0, internal.neighbour_s, ones)
    )
    upper = torch.zeros(grid.num_internal_faces, **opts)
    lower = torch.zeros(grid.num_internal_faces, **opts)
    upper[internal.single_idx] = -1.0 - skew
    lower[internal.single_idx] = -1.0 + skew
    source = torch.sin(3.0 * grid.cell_centers[:, 0]) + 0.5
    return FvMatrix(grid, degree + 2.0, upper, lower, source)


def _dense(system: LduSystem) -> Tensor:
    dense = torch.diag(system.diag)
    dense[system.upper_addr, system.lower_addr] += system.lower
    dense[system.lower_addr, system.upper_addr] += system.upper
    return dense


def _controls(**entry: object) -> GamgControls:
    return GamgControls.model_validate(entry)


def _prolongation(parent: Tensor, n_coarse: int) -> Tensor:
    weights = torch.zeros(parent.shape[0], n_coarse, dtype=torch.float64)
    weights[torch.arange(parent.shape[0]), parent] = 1.0
    return weights


class TestNumerics:
    @pytest.mark.parametrize("agglomerator", list(AgglomeratorType))
    @pytest.mark.parametrize("skew", [0.0, 0.3])
    def test_coarse_levels_are_galerkin_products(
        self, agglomerator: AgglomeratorType, skew: float
    ) -> None:
        matrix = _matrix(make_grid((8, 8, 1)), skew=skew)
        system = LduSystem.from_matrix(matrix)
        levels, maps = build_levels(
            system,
            matrix,
            _controls(agglomerator=agglomerator, nCellsInCoarsestLevel=2),
        )
        assert len(maps) == len(levels) - 1 >= 2
        for fine, coarse, parent in zip(
            levels[:-1], levels[1:], maps, strict=True
        ):
            assert parent.shape == (fine.n_cells,)
            assert coarse.n_cells < fine.n_cells
            assert int(parent.max()) + 1 == coarse.n_cells
            p = _prolongation(parent, coarse.n_cells)
            torch.testing.assert_close(_dense(coarse), p.T @ _dense(fine) @ p)

    @pytest.mark.parametrize("requested", [2, 4, 8])
    def test_coarsest_level_respects_target(self, requested: int) -> None:
        matrix = _matrix(make_grid((8, 8, 1)))
        system = LduSystem.from_matrix(matrix)
        levels, _ = build_levels(
            system, matrix, _controls(nCellsInCoarsestLevel=requested)
        )
        assert levels[-1].n_cells >= requested
        assert levels[0] is system

    def test_merge_levels_composes_maps(self) -> None:
        matrix = _matrix(make_grid((8, 8, 1)))
        system = LduSystem.from_matrix(matrix)
        single, single_maps = build_levels(
            system, matrix, _controls(nCellsInCoarsestLevel=2)
        )
        merged, merged_maps = build_levels(
            system,
            matrix,
            _controls(
                nCellsInCoarsestLevel=2,
                mergeLevels=2,
                cacheAgglomeration=False,
            ),
        )
        assert len(merged) < len(single)
        composed = single_maps[1][single_maps[0]]
        torch.testing.assert_close(merged_maps[0], composed)
        torch.testing.assert_close(_dense(merged[1]), _dense(single[2]))


class TestCache:
    def test_cached_maps_rebuild_current_coefficients(self) -> None:
        grid = make_grid()
        controls = _controls(nCellsInCoarsestLevel=2)
        first = _matrix(grid)
        build_levels(LduSystem.from_matrix(first), first, controls)
        cached = grid.cache.gamg_agglomeration
        assert isinstance(cached, CachedAgglomeration)

        scaled = first * 3.0
        levels, maps = build_levels(
            LduSystem.from_matrix(scaled), scaled, controls
        )
        assert grid.cache.gamg_agglomeration is cached
        torch.testing.assert_close(maps[0], cached.parents[0])
        uncached, _ = build_levels(
            LduSystem.from_matrix(scaled),
            scaled,
            _controls(nCellsInCoarsestLevel=2, cacheAgglomeration=False),
        )
        torch.testing.assert_close(_dense(levels[-1]), _dense(uncached[-1]))

    def test_disabled_cache_clears_grid_entry(self) -> None:
        grid = make_grid()
        matrix = _matrix(grid)
        build_levels(
            LduSystem.from_matrix(matrix),
            matrix,
            _controls(cacheAgglomeration=False),
        )
        assert grid.cache.gamg_agglomeration is None


class TestErrorHandling:
    def test_uncoupled_system_has_no_coarse_level(self) -> None:
        matrix = _matrix(make_grid())
        empty = torch.empty(0, dtype=torch.int64)
        values = torch.empty(0, dtype=torch.float64)
        system = LduSystem.from_couplings(
            torch.ones(6, dtype=torch.float64), empty, empty, values, values
        )
        with pytest.raises(ValueError, match="no coarse level"):
            build_levels(
                system,
                matrix,
                _controls(agglomerator=AgglomeratorType.ALGEBRAIC_PAIR),
            )


def _coarsest_diag(grid: AxisProjectedGrid) -> Tensor:
    matrix = _matrix(grid, skew=0.3)
    levels, _ = build_levels(
        LduSystem.from_matrix(matrix),
        matrix,
        _controls(nCellsInCoarsestLevel=2, cacheAgglomeration=False),
    )
    return levels[-1].diag


@pytest.mark.gpu
def test_coarsest_level_matches_cuda() -> None:
    assert_matches_cuda(_coarsest_diag, make_grid((8, 8, 1)))
