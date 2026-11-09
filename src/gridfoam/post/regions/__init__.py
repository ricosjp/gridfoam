"""Differentiable spatial observations on selected cells of existing grids."""

from gridfoam.post.regions.evaluator import RegionEvaluator
from gridfoam.post.regions.interfaces import IRegion
from gridfoam.post.regions.reduction import (
    region_integral,
    region_max,
    region_mean,
    region_min,
)
from gridfoam.post.regions.selection import (
    BoxRegion,
    CellSelection,
    MaskRegion,
)

__all__ = [
    "BoxRegion",
    "CellSelection",
    "IRegion",
    "MaskRegion",
    "RegionEvaluator",
    "region_integral",
    "region_max",
    "region_mean",
    "region_min",
]
