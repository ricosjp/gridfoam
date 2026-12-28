"""Per-region normalization, tolerance checks and reporting."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from tests.helpers.grids import immersed_plane_grid, make_grid

from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg._residual import ResidualCheck
from gridfoam.linalg.ldu import LduSystem
from gridfoam.meta.config.fvsolution import SolverControlsBase
from gridfoam.meta.enums import NormType


@pytest.mark.parametrize("norm", list(NormType))
@pytest.mark.parametrize("count", [1, 2])
def test_each_region_uses_the_same_stopping_rule(
    tmp_path: Path, norm: NormType, count: int
) -> None:
    grid = make_grid() if count == 1 else immersed_plane_grid(tmp_path, 8, 0.30)
    source = grid.cell_centers[:, 0]
    system = LduSystem.from_matrix(
        replace(FvMatrix.zeros(grid, ()), diag=torch.ones_like(source))
    )
    controls = SolverControlsBase(
        normType=norm, tolerance=1e-8, relTol=0.125, minIter=2
    )
    check = ResidualCheck.prepare(
        controls, system, torch.zeros_like(source), source, grid.components
    )
    initial = check.start()
    assert [r.region_id for r in initial.regions] == list(range(count))
    assert all(
        r.initial_residual == r.final_residual == 1.0 for r in initial.regions
    )
    assert not check.update(0.125 * source, 1).converged
    relative = check.update(0.0625 * source, 1)
    assert relative.converged and relative.stopped_by_rel_tol
    assert all(
        r.converged and r.final_residual == 0.0625 for r in relative.regions
    )
    assert not check.stops(relative)
    exact = check.update(torch.zeros_like(source), 2)
    assert check.stops(exact) and not exact.stopped_by_rel_tol
    assert all(r.converged and r.final_residual == 0.0 for r in exact.regions)


@pytest.mark.parametrize("norm", list(NormType))
def test_relative_limit_pairs_initial_and_final_by_region(
    tmp_path: Path, norm: NormType
) -> None:
    grid = immersed_plane_grid(tmp_path, 8, 0.30)
    regions = grid.components
    left = regions.labels == 0
    matrix = replace(
        FvMatrix.zeros(grid, ()), diag=torch.ones_like(grid.cell_volumes)
    )
    system = LduSystem.from_matrix(matrix)
    source = grid.cell_centers[:, 0]
    guess = torch.where(left, 0.0, 0.99 * source)
    controls = SolverControlsBase(normType=norm, tolerance=1e-8, relTol=0.1)
    check = ResidualCheck.prepare(controls, system, guess, source, regions)
    # Left shrinks to 1% of its starting residual. Right shrinks only to
    # 20%, even though both are below 10% of the overall initial maximum.
    residual = torch.where(left, 0.01, 0.2) * (source - guess)
    failed = check.update(residual, 1)
    assert failed.final_residual < failed.initial_residual * controls.rel_tol
    assert not failed.converged
    first, second = failed.regions
    assert (first.region_id, second.region_id) == (0, 1)
    assert first.converged and not second.converged
    assert first.final_residual == pytest.approx(0.01 * first.initial_residual)
    assert second.final_residual == pytest.approx(0.2 * second.initial_residual)
    relative = check.update(0.1 * residual, 2)
    assert relative.converged and relative.stopped_by_rel_tol
    assert all(item.converged for item in relative.regions)
    absolute = check.update(0.0 * residual, 3)
    assert absolute.converged and not absolute.stopped_by_rel_tol
    assert failed.regions == (first, second)


def test_initial_and_absolute_checks_keep_each_region(tmp_path: Path) -> None:
    grid = immersed_plane_grid(tmp_path, 8, 0.30)
    matrix = replace(
        FvMatrix.zeros(grid, ()), diag=torch.ones_like(grid.cell_volumes)
    )
    system = LduSystem.from_matrix(matrix)
    source = grid.cell_centers[:, 0]
    guess = torch.where(grid.components.labels == 0, source, 0.0)
    config = SolverControlsBase(tolerance=1e-8, relTol=0.0)
    check = ResidualCheck.prepare(
        config, system, guess, source, grid.components
    )
    start = check.start()
    assert [r.converged for r in start.regions] == [True, False]
    assert all(r.initial_residual == r.final_residual for r in start.regions)
    assert (
        max(r.initial_residual for r in start.regions) == start.initial_residual
    )
    # The highest residual moves to the opposite side of the wall.
    record = check.update(guess, 1)
    assert [r.converged for r in record.regions] == [False, True]
    assert record.final_residual == record.regions[0].final_residual
    assert record.as_singular().regions == record.regions
    full = ResidualCheck.prepare(config, system, guess, source, None)
    assert full.start().regions == ()
    assert full.update(guess, 1).regions == ()
