"""Fluxel axis-projected grids with immersed and hanging-face geometry."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, assert_never, final

import numpy as np
import torch
from fluxel import CfdAxisProjectedMesh, ICfdMesh
from jaxtyping import Bool, Float, Int
from torch import Tensor

from gridfoam.core.grid._array_convert import to_bool, to_float, to_index
from gridfoam.core.grid._fluxel_geometry import FluxelGeometry
from gridfoam.core.grid._transform import (
    IDENTITY_TRANSFORMATION,
    Transformation,
)
from gridfoam.core.grid.cache import GridDerivedCache
from gridfoam.core.grid.collapse import (
    CollapseMap,
    collapse_axis,
    has_internal_faces_along,
)
from gridfoam.core.grid.components import CellComponents
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.core.grid.internal_faces import InternalFaces
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import BoundaryKind, DomainBoundaryPatch, FaceSide
from gridfoam.utils.safe import safe_unit_vector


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


@final
class AxisProjectedGrid(IGrid):
    """Axis-projected grid with immersed owner and neighbour boundary sides."""

    def __init__(
        self,
        geometry: FluxelGeometry,
        internal: InternalFaces,
        patches: dict[PatchName, tuple[PatchFaces, ...]],
        is_immersed: Bool[Tensor, " F"],
        owner_side_face: ImmersedFaces,
        neighbour_side_face: ImmersedFaces,
        transformation: Transformation,
        collapse_map: CollapseMap | None = None,
    ):
        self._geometry = geometry
        self._collapse_map = collapse_map
        self._internal = internal
        self._patches = patches
        self._is_immersed = is_immersed
        self._owner_side_face = owner_side_face
        self._neighbour_side_face = neighbour_side_face
        self._transformation = transformation
        self._cache = GridDerivedCache()
        self._num_immersed_faces = int(is_immersed.sum().item())

    @classmethod
    def create(
        cls,
        fluxel_mesh: ICfdMesh,
        *,
        dtype: torch.dtype,
        device: torch.device,
        transformation: Transformation = IDENTITY_TRANSFORMATION,
        **kwargs: Any,  # noqa: ANN401
    ) -> AxisProjectedGrid:
        """Convert a fluxel axis-projected mesh into an ``AxisProjectedGrid``.

        Parameters
        ----------
        fluxel_mesh : ICfdMesh
            Mesh snapshot produced by fluxel. Must be a
            ``CfdAxisProjectedMesh``.
        dtype : torch.dtype
            Floating-point dtype for geometry and field values.
        device : torch.device
            Destination device for geometry and indexing tensors.
        transformation : Transformation, optional
            Rigid pose of the immersed surface. Defaults to the identity pose.
        **kwargs : object
            Extra keyword arguments accepted by ``IGrid.create``. Ignored.
        """
        if not isinstance(fluxel_mesh, CfdAxisProjectedMesh):
            raise TypeError(
                "AxisProjectedGrid.create expects a CfdAxisProjectedMesh, "
                f"got {type(fluxel_mesh).__name__}."
            )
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
        return cls._assemble(
            geometry,
            is_immersed=is_immersed,
            owner_side_face=owner_side_face,
            neighbour_side_face=neighbour_side_face,
            transformation=transformation,
            collapse_map=None,
        )

    @classmethod
    def _assemble(
        cls,
        geometry: FluxelGeometry,
        *,
        is_immersed: Bool[Tensor, " F"],
        owner_side_face: ImmersedFaces,
        neighbour_side_face: ImmersedFaces,
        transformation: Transformation,
        collapse_map: CollapseMap | None,
    ) -> AxisProjectedGrid:
        """Derive internal faces and patches from raw geometry."""
        internal = InternalFaces.from_geometry(
            geometry, is_immersed=is_immersed
        )

        # Domain patches
        patches = geometry.domain_patches()

        # Axis-projected immersed patches
        patches.update(
            _axis_projected_patches(
                geometry,
                is_immersed=is_immersed,
                owner_side_face=owner_side_face,
                neighbour_side_face=neighbour_side_face,
            )
        )

        return cls(
            geometry=geometry,
            internal=internal,
            patches=patches,
            is_immersed=is_immersed,
            owner_side_face=owner_side_face,
            neighbour_side_face=neighbour_side_face,
            transformation=transformation,
            collapse_map=collapse_map,
        )

    @property
    def dtype(self) -> torch.dtype:
        return self._geometry.dtype

    @property
    def device(self) -> torch.device:
        return self._geometry.device

    @property
    def internal(self) -> InternalFaces:
        return self._internal

    @cached_property
    def components(self) -> CellComponents:
        """Compute connectivity once per grid snapshot."""
        return CellComponents.from_faces(self.num_cells, self.internal)

    @property
    def cache(self) -> GridDerivedCache:
        return self._cache

    @property
    def patches(self) -> dict[PatchName, tuple[PatchFaces, ...]]:
        return self._patches

    def with_empty_patches(
        self, empty_patches: Iterable[DomainBoundaryPatch]
    ) -> AxisProjectedGrid:
        """Zero empty-patch areas on a copy and discard derived caches.

        Parameters
        ----------
        empty_patches : Iterable[DomainBoundaryPatch]
            Domain patches whose area vectors are set to zero.

        Returns
        -------
        AxisProjectedGrid
            Copy with those patch areas zeroed.
        """
        empty_patch_set = set(empty_patches)
        if not empty_patch_set:
            return self
        grid = self.collapse_empty_axes(empty_patch_set)
        boundary_mask = torch.zeros(
            grid._geometry.num_domain_bnd_faces,
            dtype=torch.bool,
            device=grid.device,
        )
        for patch in empty_patch_set:
            boundary_mask |= (
                grid._geometry.domain_bnd_dir_id == patch.direction_id
            )

        # fill empty patches with zero area
        geometry = replace(
            grid._geometry,
            domain_bnd_Sf=grid._geometry.domain_bnd_Sf.masked_fill(
                boundary_mask[:, None], 0
            ),
        )
        patches = dict(grid._patches)
        for name in empty_patch_set:
            patches[name] = tuple(
                replace(
                    patch_side,
                    Sf=torch.zeros_like(patch_side.Sf),
                    mag_Sf=torch.zeros_like(patch_side.mag_Sf),
                )
                for patch_side in grid.patches[name]
            )
        return AxisProjectedGrid(
            geometry=geometry,
            internal=grid._internal,
            patches=patches,
            is_immersed=grid._is_immersed,
            owner_side_face=grid._owner_side_face,
            neighbour_side_face=grid._neighbour_side_face,
            transformation=grid._transformation,
            collapse_map=grid._collapse_map,
        )

    def collapse_empty_axes(
        self, empty_patches: Iterable[DomainBoundaryPatch]
    ) -> AxisProjectedGrid:
        """Merge cells stacked along each fully ``empty`` axis.

        An axis is collapsed when both of its domain patches are in
        ``empty_patches`` and the mesh has internal faces normal to it,
        which happens when a refinement region or surface refinement
        splits a one-cell-thick 2-D mesh.  Each stack becomes one cell
        spanning the thickness, as in an OpenFOAM 2-D mesh.  Area vectors
        are not changed; ``with_empty_patches`` also zeroes them.

        Parameters
        ----------
        empty_patches : Iterable[DomainBoundaryPatch]
            Domain patches declared ``empty``.

        Returns
        -------
        AxisProjectedGrid
            ``self`` when nothing is stacked, otherwise the collapsed
            grid.  ``collapse_map`` maps the Fluxel cells and faces onto it.

        Raises
        ------
        ValueError
            The refinement or the immersed surface is not uniform through
            the thickness, so the mesh is not an extruded 2-D mesh.
        """
        empty = set(empty_patches)
        grid = self
        for axis, (minus, plus) in enumerate(_AXIS_PATCHES):
            if minus not in empty or plus not in empty:
                continue
            if not has_internal_faces_along(grid._geometry, axis):
                continue
            grid = grid._collapsed(axis)
        return grid

    def _collapsed(self, axis: int) -> AxisProjectedGrid:
        """Grid with the stacks along ``axis`` merged."""
        result = collapse_axis(self._geometry, self._is_immersed, axis)
        step = result.mapping
        mapping = (
            step
            if self._collapse_map is None
            else self._collapse_map.then(step)
        )
        return AxisProjectedGrid._assemble(
            result.geometry,
            is_immersed=result.is_immersed,
            owner_side_face=self._owner_side_face.select(step.immersed_faces),
            neighbour_side_face=self._neighbour_side_face.select(
                step.immersed_faces
            ),
            transformation=self._transformation,
            collapse_map=mapping,
        )

    @property
    def collapse_map(self) -> CollapseMap | None:
        """Map from the Fluxel mesh to this grid, or ``None``.

        ``None`` when the cells and faces are the Fluxel ones.  After
        ``collapse_empty_axes`` it records where every Fluxel cell and
        face went; output uses it to save the merged mesh.
        """
        return self._collapse_map

    @property
    def num_cells(self) -> int:
        return self._geometry.num_cells

    @property
    def num_internal_faces(self) -> int:
        return self._geometry.num_internal_faces

    @property
    def owner(self) -> Int[Tensor, " F"]:
        return self._geometry.owner

    @property
    def neighbour(self) -> Int[Tensor, " F"]:
        return self._geometry.neighbour

    @property
    def cell_centers(self) -> Float[Tensor, " C 3"]:
        return self._geometry.cell_centers

    @property
    def cell_volumes(self) -> Float[Tensor, " C"]:
        return self._geometry.cell_volumes

    @property
    def face_centers(self) -> Float[Tensor, " F 3"]:
        return self._geometry.face_centers

    @property
    def Sf(self) -> Float[Tensor, " F 3"]:
        return self._geometry.Sf

    def to(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> AxisProjectedGrid:
        patches = {
            name: tuple(
                patch_side.to(device, non_blocking=non_blocking)
                for patch_side in patch_sides
            )
            for name, patch_sides in self._patches.items()
        }
        return AxisProjectedGrid(
            geometry=self._geometry.to(device, non_blocking=non_blocking),
            internal=self._internal.to(device, non_blocking=non_blocking),
            patches=patches,
            is_immersed=self._is_immersed.to(device, non_blocking=non_blocking),
            owner_side_face=self._owner_side_face.to(
                device, non_blocking=non_blocking
            ),
            neighbour_side_face=self._neighbour_side_face.to(
                device, non_blocking=non_blocking
            ),
            transformation=self._transformation,
            collapse_map=None
            if self._collapse_map is None
            else self._collapse_map.to(device, non_blocking=non_blocking),
        )

    @property
    def packed_face_rows(self) -> int:
        return (
            self._internal.num_single_faces
            + self._geometry.num_domain_bnd_faces
            + 2 * self._num_immersed_faces
        )

    @property
    def boundary_keys(self) -> list[tuple[BoundaryKind, FaceSide]]:
        """Boundary sides on this grid."""
        return [
            (BoundaryKind.DOMAIN, FaceSide.OWNER),
            (BoundaryKind.IMMERSED, FaceSide.OWNER),
            (BoundaryKind.IMMERSED, FaceSide.NEIGHBOUR),
        ]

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
        match kind:
            case BoundaryKind.DOMAIN:
                return self._geometry.domain_bnd_owner
            case BoundaryKind.IMMERSED:
                match side:
                    case FaceSide.OWNER:
                        return self.owner[self._is_immersed]
                    case FaceSide.NEIGHBOUR:
                        return self.neighbour[self._is_immersed]
                    case _:
                        assert_never(side)
            case _:
                assert_never(kind)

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
        match kind:
            case BoundaryKind.DOMAIN:
                return self._geometry.domain_bnd_Sf
            case BoundaryKind.IMMERSED:
                immersed_sf = self.Sf[self._is_immersed]
                match side:
                    case FaceSide.OWNER:
                        return immersed_sf
                    case FaceSide.NEIGHBOUR:
                        return -immersed_sf
                    case _:
                        assert_never(side)
            case _:
                assert_never(kind)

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
        match kind:
            case BoundaryKind.DOMAIN:
                return self._geometry.num_domain_bnd_faces
            case BoundaryKind.IMMERSED:
                return self._num_immersed_faces
            case _:
                assert_never(kind)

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
        if kind is BoundaryKind.DOMAIN:
            return (
                self._geometry.domain_bnd_face_centers
                - self.cell_centers[self._geometry.domain_bnd_owner]
            )
        return self.boundary_distance(kind, side)[:, None] * safe_unit_vector(
            self.boundary_Sf(kind, side)
        )

    def boundary_centers(
        self, kind: BoundaryKind, side: FaceSide
    ) -> Float[Tensor, " Fb 3"]:
        """Return boundary points for a boundary side.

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
        if kind is BoundaryKind.DOMAIN:
            return self._geometry.domain_bnd_face_centers
        return self.cell_centers[
            self.boundary_cells(kind, side)
        ] + self.boundary_delta(kind, side)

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
        match kind:
            case BoundaryKind.DOMAIN:
                return torch.linalg.vector_norm(
                    self.boundary_delta(kind, side), dim=1
                )
            case BoundaryKind.IMMERSED:
                match side:
                    case FaceSide.OWNER:
                        return self.owner_side_face.dist
                    case FaceSide.NEIGHBOUR:
                        return self.neighbour_side_face.dist
                    case _:
                        assert_never(side)
            case _:
                assert_never(kind)

    @property
    def is_immersed(self) -> Bool[Tensor, " F"]:
        """Mask of internal faces cut by the immersed surface, shape ``[F]``."""
        return self._is_immersed

    @property
    def owner_side_face(self) -> ImmersedFaces:
        """Immersed geometry on the owner side of each cut face."""
        return self._owner_side_face

    @property
    def neighbour_side_face(self) -> ImmersedFaces:
        """Immersed geometry on the neighbour side of each cut face."""
        return self._neighbour_side_face

    @property
    def transformation(self) -> Transformation:
        """Rigid motion of the immersed surface."""
        return self._transformation


_AXIS_PATCHES = (
    (DomainBoundaryPatch.X_MINUS, DomainBoundaryPatch.X_PLUS),
    (DomainBoundaryPatch.Y_MINUS, DomainBoundaryPatch.Y_PLUS),
    (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS),
)


def _axis_projected_patches(
    geometry: FluxelGeometry,
    *,
    is_immersed: Bool[Tensor, " F"],
    owner_side_face: ImmersedFaces,
    neighbour_side_face: ImmersedFaces,
) -> dict[PatchName, tuple[PatchFaces, ...]]:
    """Owner and neighbour patch sides of each axis-projected surface patch."""
    if not is_immersed.any():
        return {}
    area = geometry.Sf[is_immersed]
    mag_area = torch.linalg.vector_norm(area, dim=1)
    unit_area = area / mag_area[:, None]
    face_centers = geometry.face_centers[is_immersed]
    owner = geometry.owner[is_immersed]
    neighbour = geometry.neighbour[is_immersed]
    owner_half = (
        ((face_centers - geometry.cell_centers[owner]) * unit_area)
        .sum(dim=1)
        .abs()
    )
    neighbour_half = (
        ((face_centers - geometry.cell_centers[neighbour]) * unit_area)
        .sum(dim=1)
        .abs()
    )

    patches: dict[PatchName, tuple[PatchFaces, ...]] = {}
    for name, patch_id in geometry.patch_name_to_id.items():
        patch_sides: list[PatchFaces] = []

        # owner patch side
        selected = owner_side_face.patch_id == patch_id
        if selected.any():
            distance = owner_side_face.dist[selected]
            patch_side = PatchFaces.from_axis_projected_patch(
                name=name,
                side=owner_side_face.side,
                mask=selected,
                adj_cells=owner[selected],
                d_vec=distance[:, None] * unit_area[selected],
                Sf=area[selected],
                near_boundary=owner_side_face.is_near[selected],
                anchor_id=owner_side_face.anchor_id[selected],
                wall_normal=owner_side_face.wall_normal[selected],
                half_width=owner_half[selected],
            )
            patch_sides.append(patch_side)

        # neighbour patch side
        selected = neighbour_side_face.patch_id == patch_id
        if selected.any():
            distance = neighbour_side_face.dist[selected]
            patch_side = PatchFaces.from_axis_projected_patch(
                name=name,
                side=neighbour_side_face.side,
                mask=selected,
                adj_cells=neighbour[selected],
                d_vec=distance[:, None] * (-unit_area[selected]),
                Sf=-area[selected],
                near_boundary=neighbour_side_face.is_near[selected],
                anchor_id=neighbour_side_face.anchor_id[selected],
                wall_normal=neighbour_side_face.wall_normal[selected],
                half_width=neighbour_half[selected],
            )
            patch_sides.append(patch_side)

        patches[name] = tuple(patch_sides)
    return patches
