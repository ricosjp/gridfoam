"""Connectivity of cell pairs joined by open internal faces."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Int
from torch import Tensor

from gridfoam.core.grid.internal_faces import InternalFaces


@dataclass(frozen=True, eq=False)
class CellComponents:
    """Contiguous component labels and the smallest cell of each region."""

    labels: Int[Tensor, " C"]
    first: Int[Tensor, " R"]
    has_singleton: bool

    @classmethod
    def from_faces(cls, num_cells: int, faces: InternalFaces) -> CellComponents:
        """Label cells connected by open faces, including periodic seams.

        Parameters
        ----------
        num_cells : int
            Number of grid cells, including isolated cells.
        faces : InternalFaces
            Uncut owner and neighbour pairs.

        Returns
        -------
        CellComponents
            Labels on the device of the face indices.
        """
        # Hook larger labels to smaller ones, then shortcut parent chains.
        # Keep all edges and labels on device, including for a CUDA grid.
        owner = faces.owner_s
        neighbour = faces.neighbour_s
        parent = torch.arange(num_cells, device=owner.device)
        while True:
            left, right = parent[owner], parent[neighbour]
            updated = parent.scatter_reduce(
                0,
                torch.maximum(left, right),
                torch.minimum(left, right),
                "amin",
            )
            updated = updated[updated]
            if torch.equal(parent, updated):
                break
            parent = updated
        first, labels, sizes = torch.unique(
            parent, sorted=True, return_inverse=True, return_counts=True
        )
        return cls(labels, first, bool((sizes == 1).any()))
