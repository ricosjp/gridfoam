"""Discrete intersections and continuous wall geometry for one grid snapshot."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType

import numpy as np
import torch
from fluxel import CfdAxisProjectedMesh
from jaxtyping import Bool, Float, Int
from torch import Tensor

from gridfoam.core.grid._array_convert import to_bool, to_float, to_index
from gridfoam.core.grid._fluxel_geometry import FluxelGeometry
from gridfoam.core.grid._transform import (
    IDENTITY_TRANSFORMATION,
    Transformation,
)
from gridfoam.core.grid.collapse import (
    CollapseMap,
)
from gridfoam.meta.enums import FaceSide


@dataclass(frozen=True)
class ImmersedFaces:
    """One side of every background face cut by the immersed surface.

    Attributes
    ----------
    side : FaceSide
        Owner or neighbour side.
    patch_id : torch.Tensor
        Surface patch id, ``[Fi]``.
    anchor_id : torch.Tensor
        Surface-mesh face anchoring this side, ``[Fi]``.
    dist : torch.Tensor
        Distance from the cell center to the boundary, ``[Fi]``.
    is_near : torch.Tensor
        Cell center lies on the boundary (Gibou snapping), ``[Fi]``.
    wall_normal : torch.Tensor
        Wall normal, ``[Fi 3]``.
    """

    side: FaceSide
    patch_id: Int[Tensor, " Fi"]
    anchor_id: Int[Tensor, " Fi"]
    dist: Float[Tensor, " Fi"]
    is_near: Bool[Tensor, " Fi"]
    wall_normal: Float[Tensor, " Fi 3"]

    @classmethod
    def from_ndarrays(
        cls,
        side: FaceSide,
        patch_id: np.ndarray,
        anchor_id: np.ndarray,
        dist: np.ndarray,
        is_near: np.ndarray,
        wall_normal: np.ndarray,
        dtype: torch.dtype,
        device: torch.device,
    ) -> ImmersedFaces:
        """Copy one side of a fluxel cut face onto ``device``.

        Parameters
        ----------
        side : FaceSide
            Owner or neighbour side of the copied cut faces.
        patch_id : np.ndarray
            Surface patch id of each cut face.
        anchor_id : np.ndarray
            Surface-mesh face that anchors each side.
        dist : np.ndarray
            Distance from each cell center to the boundary.
        is_near : np.ndarray
            True where the cell center lies on the boundary.
        wall_normal : np.ndarray
            Wall normal of each cut face.
        dtype : torch.dtype
            Floating-point dtype of ``dist`` and ``wall_normal``.
        device : torch.device
            Device that stores the copied tensors.

        Returns
        -------
        ImmersedFaces
            One side of the cut faces, stored on ``device``.
        """
        return cls(
            side=side,
            patch_id=to_index(patch_id, device=device),
            anchor_id=to_index(anchor_id, device=device),
            dist=to_float(dist, dtype=dtype, device=device),
            is_near=to_bool(is_near, device=device),
            wall_normal=to_float(wall_normal, dtype=dtype, device=device),
        )

    def select(self, index: Int[Tensor, " Fn"]) -> ImmersedFaces:
        """Return the cut faces at ``index``, in that order.

        Parameters
        ----------
        index : torch.Tensor
            Positions in this set of cut faces, ``[Fn]``.

        Returns
        -------
        ImmersedFaces
            The selected cut faces.
        """
        return ImmersedFaces(
            side=self.side,
            patch_id=self.patch_id[index],
            anchor_id=self.anchor_id[index],
            dist=self.dist[index],
            is_near=self.is_near[index],
            wall_normal=self.wall_normal[index],
        )

    def to(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> ImmersedFaces:
        """Return these cut-face tensors on ``device``.

        The original object is unchanged.

        Parameters
        ----------
        device : torch.device or str
            Target device. Aliases such as "cuda" are resolved.
        non_blocking : bool, optional
            Allow an asynchronous copy when the tensors support it.

        Returns
        -------
        ImmersedFaces
            Cut faces whose tensors live on ``device``.
        """
        return ImmersedFaces(
            side=self.side,
            patch_id=self.patch_id.to(device, non_blocking=non_blocking),
            anchor_id=self.anchor_id.to(device, non_blocking=non_blocking),
            dist=self.dist.to(device, non_blocking=non_blocking),
            is_near=self.is_near.to(device, non_blocking=non_blocking),
            wall_normal=self.wall_normal.to(device, non_blocking=non_blocking),
        )

    def validate_for(
        self, background: FluxelGeometry, count: int, patch_ids: Tensor
    ) -> None:
        """Check face data against the intersection mask and patch IDs."""
        side = self.side
        for data, dtype, shape in (
            (self.patch_id, torch.long, (count,)),
            (self.anchor_id, torch.long, (count,)),
            (self.is_near, torch.bool, (count,)),
            (self.dist, background.dtype, (count,)),
            (self.wall_normal, background.dtype, (count, 3)),
        ):
            if (
                data.shape != shape
                or data.dtype != dtype
                or data.device != background.device
            ):
                raise ValueError(f"invalid {side} face shape, dtype or device")
        if count == 0:
            return
        valid = (
            torch.isin(self.patch_id, patch_ids)
            & torch.isfinite(self.dist)
            & (self.dist >= 0)
            & torch.isfinite(self.wall_normal).all(dim=1)
            & (self.wall_normal != 0).any(dim=1)
        )
        if not valid.all():
            raise ValueError(f"invalid {side} patch ID, distance or normal")


@dataclass(frozen=True, eq=False)
class AxisSide:
    """Discrete data in the order of the cut background faces.

    Attributes
    ----------
    patch_id : torch.Tensor
        Surface patch identifier for each of the ``Fi`` cut faces, ``[Fi]``.
    anchor_id : torch.Tensor
        Surface mesh face that anchors each intersection, ``[Fi]``.
    is_near : torch.Tensor
        Mask of cell centers treated as lying on the wall, ``[Fi]``.
    """

    patch_id: Int[Tensor, " Fi"]
    anchor_id: Int[Tensor, " Fi"]
    is_near: Bool[Tensor, " Fi"]


@dataclass(frozen=True, eq=False)
class AxisIntersections:
    """Cut topology tied to a particular background and face order.

    Attributes
    ----------
    background : FluxelGeometry
        Grid geometry before applying the cut mask.
    is_immersed : torch.Tensor
        Mask of cut faces among all internal faces, ``[F]``.
    owner : AxisSide
        Patch and anchor identifiers on the owner side of each cut.
    neighbour : AxisSide
        Corresponding data on the neighbour side, in the same cut order.
    patch_name_to_id : Mapping[str, int]
        Lookup from a surface patch name to its integer identifier.
    transformation : Transformation
        Rigid motion applied to the immersed surface.
    collapse_map : CollapseMap or None
        Mapping from the original mesh when cell stacks have been merged.
    """

    background: FluxelGeometry
    is_immersed: Bool[Tensor, " F"]
    owner: AxisSide
    neighbour: AxisSide
    patch_name_to_id: Mapping[str, int]
    transformation: Transformation = IDENTITY_TRANSFORMATION
    collapse_map: CollapseMap | None = None


@dataclass(frozen=True, eq=False)
class AxisWallSide:
    """Continuous wall inputs for one side of a cut.

    Attributes
    ----------
    dist : torch.Tensor
        Axial distance from the cell center to the wall, ``[Fi]``.
    wall_normal : torch.Tensor
        Surface normal at each cut, ``[Fi, 3]``.
    """

    dist: Float[Tensor, " Fi"]
    wall_normal: Float[Tensor, " Fi 3"]


@dataclass(frozen=True, eq=False)
class AxisWallGeometry:
    """Pair wall distances and normals with the cuts they describe.

    Attributes
    ----------
    intersections : AxisIntersections
        Defines the cut faces and their order in both sets of wall tensors.
    owner : AxisWallSide
        Wall geometry as seen from the owner cells.
    neighbour : AxisWallSide
        Wall geometry as seen from the neighbour cells.
    """

    intersections: AxisIntersections
    owner: AxisWallSide
    neighbour: AxisWallSide

    @cached_property
    def owner_faces(self) -> ImmersedFaces:
        """Owner side with its discrete and continuous data in face order."""
        return self._faces(FaceSide.OWNER)

    @cached_property
    def neighbour_faces(self) -> ImmersedFaces:
        """Neighbour side in the same order as the owner side."""
        return self._faces(FaceSide.NEIGHBOUR)

    def _faces(self, side: FaceSide) -> ImmersedFaces:
        cuts = self.intersections
        discrete = cuts.owner if side is FaceSide.OWNER else cuts.neighbour
        wall = self.owner if side is FaceSide.OWNER else self.neighbour
        return ImmersedFaces(
            side,
            discrete.patch_id,
            discrete.anchor_id,
            wall.dist,
            discrete.is_near,
            wall.wall_normal,
        )

    @classmethod
    def from_fluxel(
        cls,
        fluxel_mesh: CfdAxisProjectedMesh,
        *,
        dtype: torch.dtype,
        device: torch.device,
        transformation: Transformation,
    ) -> AxisWallGeometry:
        """Convert a Fluxel snapshot into background, cuts and wall tensors."""
        ap = fluxel_mesh.ap
        is_immersed = to_bool(ap.is_immersed_face, device=device)
        owner_side_face = ImmersedFaces.from_ndarrays(
            side=FaceSide.OWNER,
            patch_id=ap.owner_bnd_patch_id,
            anchor_id=ap.owner_bnd_anchor_id,
            dist=ap.dist_owner_to_bnd,
            is_near=ap.owner_near_boundary,
            wall_normal=ap.owner_bnd_normal,
            dtype=dtype,
            device=device,
        )
        neighbour_side_face = ImmersedFaces.from_ndarrays(
            side=FaceSide.NEIGHBOUR,
            patch_id=ap.neighbour_bnd_patch_id,
            anchor_id=ap.neighbour_bnd_anchor_id,
            dist=ap.dist_neighbour_to_bnd,
            is_near=ap.neighbour_near_boundary,
            wall_normal=ap.neighbour_bnd_normal,
            dtype=dtype,
            device=device,
        )

        geometry = FluxelGeometry.from_fluxel(
            fluxel_mesh, dtype=dtype, device=device
        )
        return cls.from_faces(
            geometry,
            is_immersed,
            owner_side_face,
            neighbour_side_face,
            fluxel_mesh.patch_name_to_id,
            transformation,
            None,
        )

    @classmethod
    def from_faces(
        cls,
        background: FluxelGeometry,
        mask: Bool[Tensor, " F"],
        owner: ImmersedFaces,
        neighbour: ImmersedFaces,
        names: Mapping[str, int],
        transformation: Transformation,
        collapse_map: CollapseMap | None,
    ) -> AxisWallGeometry:
        """Split a Fluxel snapshot without detaching continuous quantities."""
        cuts = AxisIntersections(
            background,
            mask,
            AxisSide(owner.patch_id, owner.anchor_id, owner.is_near),
            AxisSide(
                neighbour.patch_id, neighbour.anchor_id, neighbour.is_near
            ),
            MappingProxyType(dict(names)),
            transformation,
            collapse_map,
        )
        return cls(
            cuts,
            AxisWallSide(owner.dist, owner.wall_normal),
            AxisWallSide(neighbour.dist, neighbour.wall_normal),
        )

    def validate_for(
        self,
        background: FluxelGeometry,
        cuts: AxisIntersections,
    ) -> None:
        """Reject mixed snapshots and malformed input before indexing faces."""
        if cuts.background is not background or self.intersections is not cuts:
            raise ValueError(
                "axis-projected inputs belong to different snapshots"
            )
        mask = cuts.is_immersed
        if (
            mask.shape != background.owner.shape
            or mask.dtype != torch.bool
            or mask.device != background.device
        ):
            raise ValueError("invalid background intersection mask")
        count = int(mask.sum())
        ids = torch.tensor(
            list(cuts.patch_name_to_id.values()),
            dtype=torch.long,
            device=background.device,
        )
        for faces in (self.owner_faces, self.neighbour_faces):
            faces.validate_for(background, count, ids)
