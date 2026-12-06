"""Pair agglomeration, Galerkin matrices and cached restriction maps."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from tests.helpers.matrices import dense_ldu, five_point_matrix
from torch import Tensor

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.linalg._agglomeration import CachedAgglomeration, build_levels
from gridfoam.linalg.ldu import LduSystem
from gridfoam.meta.config.fvsolution import GamgControls
from gridfoam.meta.enums import AgglomeratorType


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
        matrix = five_point_matrix(make_grid((8, 8, 1)), skew=skew)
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
            torch.testing.assert_close(
                dense_ldu(coarse), p.T @ dense_ldu(fine) @ p
            )

    @pytest.mark.parametrize("requested", [2, 4, 8])
    def test_coarsest_level_respects_target(self, requested: int) -> None:
        matrix = five_point_matrix(make_grid((8, 8, 1)))
        system = LduSystem.from_matrix(matrix)
        levels, _ = build_levels(
            system, matrix, _controls(nCellsInCoarsestLevel=requested)
        )
        assert levels[-1].n_cells >= requested
        assert levels[0] is system

    def test_merge_levels_composes_maps(self) -> None:
        matrix = five_point_matrix(make_grid((8, 8, 1)))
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
        torch.testing.assert_close(dense_ldu(merged[1]), dense_ldu(single[2]))

    def test_cached_maps_rebuild_current_coefficients(self) -> None:
        grid = make_grid()
        controls = _controls(nCellsInCoarsestLevel=2)
        first = five_point_matrix(grid)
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
        torch.testing.assert_close(
            dense_ldu(levels[-1]), dense_ldu(uncached[-1])
        )

    def test_disabled_cache_clears_grid_entry(self) -> None:
        grid = make_grid()
        matrix = five_point_matrix(grid)
        build_levels(
            LduSystem.from_matrix(matrix),
            matrix,
            _controls(cacheAgglomeration=False),
        )
        assert grid.cache.gamg_agglomeration is None


class TestErrorHandling:
    def test_uncoupled_system_raises_no_coarse_level(self) -> None:
        matrix = five_point_matrix(make_grid())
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
    matrix = five_point_matrix(grid, skew=0.3)
    levels, _ = build_levels(
        LduSystem.from_matrix(matrix),
        matrix,
        _controls(nCellsInCoarsestLevel=2, cacheAgglomeration=False),
    )
    return levels[-1].diag


@pytest.mark.gpu
def test_coarsest_level_matches_cuda() -> None:
    assert_matches_cuda(_coarsest_diag, make_grid((8, 8, 1)))
