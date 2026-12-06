"""Bind named region queries to a grid and evaluate explicit cell fields."""

from __future__ import annotations

from collections.abc import Mapping

from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config.base import Float3
from gridfoam.meta.config.regions import (
    BoxRegionConfig,
    RegionStatisticsConfig,
)
from gridfoam.meta.enums import RegionOperation
from gridfoam.meta.field_names import FieldName, field_name
from gridfoam.post.regions.interfaces import IRegion
from gridfoam.post.regions.reduction import (
    region_integral,
    region_max,
    region_mean,
    region_min,
)
from gridfoam.post.regions.selection import BoxRegion, CellSelection

_REDUCTIONS = {
    RegionOperation.MEAN: region_mean,
    RegionOperation.MIN: region_min,
    RegionOperation.MAX: region_max,
    RegionOperation.INTEGRAL: region_integral,
}


class RegionEvaluator:
    """Reusable cell selections and differentiable named observations.

    Supply the current fields on every call; results retain autograd and
    are never cached. Create a new evaluator after remeshing. This class
    does not schedule evaluations or write files.

    Parameters
    ----------
    grid : IGrid
        Grid the selections are made on.
    config : RegionStatisticsConfig
        Named queries.
    regions : mapping of str to IRegion, optional
        Regions that queries name instead of giving a box.

    Raises
    ------
    ValueError
        A query names a region not in ``regions``, or a region selects
        no cell.
    """

    def __init__(
        self,
        grid: IGrid,
        config: RegionStatisticsConfig,
        regions: Mapping[str, IRegion] | None = None,
    ) -> None:
        self.grid = grid
        self.config = config
        self.selections: dict[str, CellSelection] = {}
        named = dict(regions or {})
        cache: dict[tuple[Float3, Float3] | str, CellSelection] = {}
        for name, query in config.queries.items():
            region = query.region
            key = (
                region
                if isinstance(region, str)
                else (region.lower, region.upper)
            )
            try:
                if key not in cache:
                    cache[key] = _region(region, named).select(grid)
                self.selections[name] = cache[key]
            except ValueError as exc:
                raise ValueError(f"regionStatistics.{name}: {exc}") from exc

    def evaluate(
        self, fields: Mapping[FieldName, CellField]
    ) -> dict[str, Tensor]:
        """Evaluate all configured queries without converting to scalars.

        Parameters
        ----------
        fields : mapping of FieldName to CellField
            Cell fields named by the configured queries.

        Returns
        -------
        dict of str to Tensor
            One tensor per configured query name.

        Raises
        ------
        ValueError
            A query names an unknown field, or its reduction rejects the
            field.
        """
        results: dict[str, Tensor] = {}
        for name, query in self.config.queries.items():
            label = field_name(query.field)
            if label not in fields:
                raise ValueError(
                    f"regionStatistics.{name}: unknown field {query.field!r}"
                )
            try:
                results[name] = _REDUCTIONS[query.operation](
                    fields[label],
                    self.selections[name],
                    component=query.component,
                    magnitude=query.magnitude,
                )
            except ValueError as exc:
                raise ValueError(f"regionStatistics.{name}: {exc}") from exc
        return results


def _region(
    region: BoxRegionConfig | str, named: Mapping[str, IRegion]
) -> IRegion:
    """Return the region a query selects."""
    if not isinstance(region, str):
        return BoxRegion(region.lower, region.upper)
    if region not in named:
        raise ValueError(f"unknown region {region!r}")
    return named[region]
