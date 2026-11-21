"""Contract for selecting cells on a supplied computational grid."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from gridfoam.core.grid.interfaces import IGrid

if TYPE_CHECKING:
    from gridfoam.post.regions.selection import CellSelection


class IRegion(ABC):
    """Select cells on a supplied computational grid."""

    @abstractmethod
    def select(self, grid: IGrid) -> CellSelection:
        """Select at least one cell, or raise ``ValueError``.

        Parameters
        ----------
        grid : IGrid
            Grid whose cells are tested.

        Returns
        -------
        CellSelection
            At least one selected cell.

        Raises
        ------
        ValueError
            The region contains no cell.
        """
        ...
