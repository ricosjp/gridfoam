"""``grid.cache`` is per grid and is discarded by ``with_empty_patches``."""

from __future__ import annotations

from tests.helpers.grids import refined_grid

from gridfoam.boundary.conditions.basic import EmptyBC, ZeroGradientBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid._cache import GridDerivedCache
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv import grad
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import DomainBoundaryPatch, GradScheme
from gridfoam.meta.field_names import field_name
from gridfoam.utils.dimensions import dimless


def _zero_gradient(grid: AxisProjectedGrid) -> CellField:
    """Corrected scalar with zero gradient on every patch that has area.

    Parameters
    ----------
    grid : AxisProjectedGrid
        Grid that owns the cells.

    Returns
    -------
    CellField
        Zero field after ``correct_boundary``.
    """
    conditions: dict[PatchName, ZeroGradientBC | EmptyBC] = {}
    for name, blocks in grid.patches.items():
        if all(block.Sf.abs().sum().item() == 0.0 for block in blocks):
            conditions[name] = EmptyBC()
        else:
            conditions[name] = ZeroGradientBC()
    field = CellField.zeros(grid, dimless, name=field_name("psi"))
    return correct_boundary(field.with_boundary_conditions(conditions))


def test_grid_cache_exists_and_with_empty_patches_discards_it() -> None:
    """A copied grid has a new, empty derived cache.

    An empty patch list returns the same grid, cache included.
    """
    grid = refined_grid()
    assert isinstance(grid.cache, GridDerivedCache)
    grad(_zero_gradient(grid), GradScheme.LEAST_SQUARES)
    assert grid.cache.lsq_face_idx is not None
    assert grid.cache.lsq_ata_inv is not None

    copied = grid.with_empty_patches(
        (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS)
    )
    assert copied is not grid
    assert isinstance(copied.cache, GridDerivedCache)
    assert copied.cache is not grid.cache
    assert copied.cache.lsq_face_idx is None
    assert copied.cache.lsq_ata_inv is None
    assert copied.cache.ldu_face_order is None
    assert copied.cache.gamg_agglomeration is None
    assert grid.cache.lsq_face_idx is not None
    assert grid.with_empty_patches(()) is grid
