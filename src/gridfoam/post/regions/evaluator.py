"""Bind named region queries to a grid and evaluate explicit cell fields."""

from __future__ import annotations

from collections.abc import Mapping

from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config.base import Float3
from gridfoam.meta.config.regions import RegionStatisticsConfig
from gridfoam.meta.enums import RegionOperation
from gridfoam.meta.field_names import FieldName, field_name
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
    """

    def __init__(self, grid: IGrid, config: RegionStatisticsConfig) -> None:
        self.grid = grid
        self.config = config
        self.selections: dict[str, CellSelection] = {}
        boxes: dict[tuple[Float3, Float3], CellSelection] = {}
        for name, query in config.queries.items():
            bounds = (query.region.lower, query.region.upper)
            try:
                if bounds not in boxes:
                    boxes[bounds] = BoxRegion(*bounds).select(grid)
                self.selections[name] = boxes[bounds]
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
