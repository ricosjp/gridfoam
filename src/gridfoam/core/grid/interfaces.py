"""Grid interface for cell geometry, boundary sides and device transfers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from typing import Any

import torch
from fluxel import ICfdMesh
from jaxtyping import Float, Int
from torch import Tensor

from gridfoam.core.grid.cache import GridDerivedCache
from gridfoam.core.grid.collapse import CollapseMap
from gridfoam.core.grid.components import CellComponents
from gridfoam.core.grid.internal_faces import InternalFaces
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.config.patch_name import DomainBoundaryPatch, PatchName
from gridfoam.meta.enums import BoundaryKind, FaceSide


# -------------------------------------------------------------------
# Grid interface
# -------------------------------------------------------------------
class IGrid(ABC):
    """Provide cell geometry, face connectivity and boundary sides.

    ``C`` counts cells. ``F`` counts all internal faces, including faces
    cut by an immersed surface. ``Fs`` counts only uncut internal faces.

    Use ``boundary_keys`` to iterate over valid pairs of boundary kind
    and side. A domain boundary has an owner side. An immersed cut can
    have both an owner and a neighbour side, each with its own adjacent
    cell and outward normal. ``Fb`` counts faces on one such side and
    ``Fp`` counts the faces selected by one patch on that side.
    """

    @classmethod
    @abstractmethod
    def create[G: IGrid](
        cls: type[G],
        fluxel_mesh: ICfdMesh,
        *,
        dtype: torch.dtype,
        device: torch.device,
        **kwargs: Any,  # noqa: ANN401
    ) -> G:
        """Create a new grid from a Fluxel mesh.

        Parameters
        ----------
        fluxel_mesh : ICfdMesh
            Fluxel mesh that supplies the grid geometry.
        dtype : torch.dtype
            Floating-point dtype of the geometry tensors.
        device : torch.device
            Device that stores the geometry tensors.
        **kwargs : Any
            Backend-specific options for the concrete grid.

        Returns
        -------
        IGrid
            Grid of the calling class, created from ``fluxel_mesh``.
        """
        ...

    @property
    @abstractmethod
    def dtype(self) -> torch.dtype:
        """Floating-point dtype used for field tensors."""
        ...

    @property
    @abstractmethod
    def device(self) -> torch.device:
        """Actual tensor device, including the CUDA index when applicable."""
        ...

    @property
    @abstractmethod
    def internal(self) -> InternalFaces:
        """Single-sided internal faces and hanging-node data.

        These faces exclude immersed cuts, so their length is ``Fs``
        rather than ``F``.
        """
        ...

    @property
    @abstractmethod
    def components(self) -> CellComponents:
        """Cell regions connected through the open internal faces."""
        ...

    @property
    @abstractmethod
    def cache(self) -> GridDerivedCache:
        """Mutable cache of quantities derived from this grid."""
        ...

    @property
    @abstractmethod
    def patches(self) -> Mapping[PatchName, tuple[PatchFaces, ...]]:
        """Mapping from patch name to its patch sides."""
        ...

    @abstractmethod
    def with_empty_patches(
        self, empty_patches: Iterable[DomainBoundaryPatch]
    ) -> IGrid:
        """Return a grid with the selected patches marked as empty.

        Parameters
        ----------
        empty_patches : Iterable[DomainBoundaryPatch]
            Domain patches that are marked as empty.

        Returns
        -------
        IGrid
            Grid with those patches marked as empty.
        """
        ...

    @property
    @abstractmethod
    def collapse_map(self) -> CollapseMap | None:
        """Map from the Fluxel mesh to this grid, or ``None``.

        ``None`` when the grid cells and faces are the Fluxel ones.  A grid
        that merges stacked cells of a one-cell-thick mesh returns where
        each Fluxel cell and face went, so output can describe the merged
        mesh.
        """
        ...

    @property
    @abstractmethod
    def num_cells(self) -> int:
        """Number of cells ``C``."""
        ...

    @property
    @abstractmethod
    def num_internal_faces(self) -> int:
        """Number of internal faces ``F``, including immersed cuts."""
        ...

    @property
    @abstractmethod
    def owner(self) -> Int[Tensor, " F"]:
        """Owner cell indices for internal faces, shape ``[F]``."""
        ...

    @property
    @abstractmethod
    def neighbour(self) -> Int[Tensor, " F"]:
        """Neighbour cell indices for internal faces, shape ``[F]``."""
        ...

    @property
    @abstractmethod
    def cell_centers(self) -> Float[Tensor, " C 3"]:
        """Cell centers with shape ``[C, 3]``."""
        ...

    @property
    @abstractmethod
    def cell_volumes(self) -> Float[Tensor, " C"]:
        """Cell volumes with shape ``[C]``."""
        ...

    @property
    @abstractmethod
    def face_centers(self) -> Float[Tensor, " F 3"]:
        """Internal-face centers with shape ``[F, 3]``."""
        ...

    @property
    @abstractmethod
    def Sf(self) -> Float[Tensor, " F 3"]:
        """Internal-face area vectors with shape ``[F, 3]``."""
        ...

    @abstractmethod
    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> IGrid:
        """Return a grid on ``device`` without changing the original grid.

        Tensors already on the target device may share storage. The returned
        grid reports the actual tensor device, with aliases resolved.

        Parameters
        ----------
        device : torch.device or str
            Target device. Aliases such as "cuda" are resolved.
        non_blocking : bool, optional
            Allow an asynchronous copy when the tensors support it.

        Returns
        -------
        IGrid
            Grid whose tensors live on ``device``.
        """
        ...

    @property
    @abstractmethod
    def packed_face_rows(self) -> int:
        """Number of rows when internal faces and boundary sides are packed."""
        ...

    @property
    @abstractmethod
    def boundary_keys(self) -> list[tuple[BoundaryKind, FaceSide]]:
        """Boundary sides on this grid."""
        ...

    @abstractmethod
    def boundary_cells(
        self, kind: BoundaryKind, side: FaceSide
    ) -> Int[Tensor, " Fb"]:
        """Return adjacent cell indices for a boundary side.

        Parameters
        ----------
        kind : BoundaryKind
            Domain or immersed boundary.
        side : FaceSide
            Owner or neighbour side of that boundary.

        Returns
        -------
        torch.Tensor
            Adjacent cell indices of that side, with shape ``[Fb]``.
        """
        ...

    @abstractmethod
    def boundary_Sf(
        self, kind: BoundaryKind, side: FaceSide
    ) -> Float[Tensor, " Fb 3"]:
        """Return outward area vectors for a boundary side.

        Parameters
        ----------
        kind : BoundaryKind
            Domain or immersed boundary.
        side : FaceSide
            Owner or neighbour side of that boundary.

        Returns
        -------
        torch.Tensor
            Outward area vectors of that side, with shape ``[Fb, 3]``.
        """
        ...

    @abstractmethod
    def boundary_side_size(self, kind: BoundaryKind) -> int:
        """Return the number of faces in a boundary side.

        Parameters
        ----------
        kind : BoundaryKind
            Boundary whose faces are counted.

        Returns
        -------
        int
            Number of faces belonging to ``kind``.
        """
        ...

    @abstractmethod
    def boundary_delta(
        self, kind: BoundaryKind, side: FaceSide
    ) -> Float[Tensor, " Fb 3"]:
        """Return cell-center-to-boundary vectors for a boundary side.

        Parameters
        ----------
        kind : BoundaryKind
            Domain or immersed boundary.
        side : FaceSide
            Owner or neighbour side of that boundary.

        Returns
        -------
        torch.Tensor
            Vectors from the cell centers to that side, shape ``[Fb, 3]``.
        """
        ...

    @abstractmethod
    def boundary_distance(
        self, kind: BoundaryKind, side: FaceSide
    ) -> Float[Tensor, " Fb"]:
        """Return cell-center distances to the faces of a boundary side.

        Parameters
        ----------
        kind : BoundaryKind
            Domain or immersed boundary.
        side : FaceSide
            Owner or neighbour side of that boundary.

        Returns
        -------
        torch.Tensor
            Distances from the cell centers to that side, shape ``[Fb]``.
        """
        ...

    @abstractmethod
    def boundary_centers(
        self, kind: BoundaryKind, side: FaceSide
    ) -> Float[Tensor, " Fb 3"]:
        """Return boundary points for a boundary side.

        Each point is the adjacent cell center plus ``boundary_delta``.

        Parameters
        ----------
        kind : BoundaryKind
            Domain or immersed boundary.
        side : FaceSide
            Owner or neighbour side of that boundary.

        Returns
        -------
        torch.Tensor
            Boundary points of that side, with shape ``[Fb, 3]``.
        """
        ...
