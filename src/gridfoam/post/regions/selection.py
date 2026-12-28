"""Select existing cells without changing their grid or boundary conditions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import final, override

import torch
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config.base import Float3
from gridfoam.meta.config.regions import validate_box_bounds
from gridfoam.post.regions.interfaces import IRegion


@dataclass(frozen=True)
class CellSelection:
    """A nonempty subset of one grid, in original cell order.

    ``mask`` is a boolean tensor of shape ``[grid.num_cells]``. It is
    copied to the grid device so later changes to the input mask do not
    change the selection. The selected cells retain their full volumes;
    this is not a geometric clipping operation or a new solver field.
    """

    grid: IGrid
    mask: Tensor
    indices: Tensor = field(init=False)

    def __post_init__(self) -> None:
        if self.mask.dtype != torch.bool or self.mask.shape != (
            self.grid.num_cells,
        ):
            raise ValueError(
                "region mask must be boolean with one entry per cell"
            )
        mask = self.mask.to(device=self.grid.device).clone()
        indices = mask.nonzero(as_tuple=True)[0]
        if indices.numel() == 0:
            raise ValueError("region contains no cell centers")
        volumes = self.grid.cell_volumes[indices]
        if not torch.isfinite(volumes).all() or not (volumes > 0).all():
            raise ValueError(
                "selected cell volumes must be finite and positive"
            )
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "indices", indices)

    @property
    def cell_centers(self) -> Tensor:
        """Selected centers, with shape ``[N, 3]``."""
        return self.grid.cell_centers[self.indices]

    @property
    def cell_volumes(self) -> Tensor:
        """Full selected cell volumes, with shape ``[N]``."""
        return self.grid.cell_volumes[self.indices]

    def values(self, value: CellField) -> Tensor:
        """Extract ``[N, *component_shape]`` values, retaining autograd.

        Rebuild the selection after remeshing, even if the cell count is
        unchanged. Fields must belong to the exact grid selected here.

        Parameters
        ----------
        value : CellField
            Field on this selection's grid and device.

        Returns
        -------
        Tensor
            Selected values, shape ``[N, *component_shape]``.

        Raises
        ------
        ValueError
            ``value`` belongs to another grid or device.
        """
        if value.grid is not self.grid:
            raise ValueError(f"{value.name}: field belongs to a different grid")
        if value.data.device != self.indices.device:
            raise ValueError(
                f"{value.name}: field and selection devices differ"
            )
        return value.data[self.indices]


@final
@dataclass(frozen=True)
class BoxRegion(IRegion):
    """Axis-aligned box in world coordinates, including both endpoints.

    Membership uses cell centers. Cells crossing the box boundary are
    included with their entire volume if their center lies inside. Solid
    cells are not automatically excluded. Box membership is discrete and
    does not provide derivatives with respect to box bounds or topology.

    Attributes
    ----------
    lower : Float3
        Inclusive minimum coordinates in ``(x, y, z)`` order.
    upper : Float3
        Inclusive maximum coordinates in the same order.
    """

    lower: Float3
    upper: Float3

    def __post_init__(self) -> None:
        if len(self.lower) != 3 or len(self.upper) != 3:
            raise ValueError("box bounds must each contain three coordinates")
        validate_box_bounds(self.lower, self.upper)

    @override
    def select(self, grid: IGrid) -> CellSelection:
        """Select cell centers inside the closed box on this grid.

        Parameters
        ----------
        grid : IGrid
            Grid whose cell centers are tested.

        Returns
        -------
        CellSelection
            Cells whose centers lie in the closed box.

        Raises
        ------
        ValueError
            No cell center lies in the box, or a selected volume is not
            finite and positive.
        """
        lower = torch.tensor(self.lower, dtype=grid.dtype, device=grid.device)
        upper = torch.tensor(self.upper, dtype=grid.dtype, device=grid.device)
        centers = grid.cell_centers
        return CellSelection(
            grid, ((centers >= lower) & (centers <= upper)).all(1)
        )


@final
class MaskRegion(IRegion):
    """Explicit boolean cell mask tied to one grid.

    For example, combine ``box.select(grid).mask & fluid_mask`` to
    restrict a box to known fluid cells. A mask cannot be reused on a
    remeshed grid; construct it again from the new geometry instead.
    """

    def __init__(self, grid: IGrid, mask: Tensor) -> None:
        self._selection = CellSelection(grid, mask)

    @override
    def select(self, grid: IGrid) -> CellSelection:
        """Return the selection, rejecting any other grid.

        Parameters
        ----------
        grid : IGrid
            Grid that must be the grid stored on this region.

        Returns
        -------
        CellSelection
            The stored selection.

        Raises
        ------
        ValueError
            ``grid`` is not the grid this region was built on.
        """
        if grid is not self._selection.grid:
            raise ValueError("mask region belongs to a different grid")
        return self._selection
