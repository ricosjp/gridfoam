"""Fluxel axis-projected grids with immersed and hanging-face geometry."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any, assert_never, final

import torch
from fluxel import CfdAxisProjectedMesh, ICfdMesh
from jaxtyping import Bool, Float, Int
from torch import Tensor

from gridfoam.core.grid._fluxel_geometry import FluxelGeometry
from gridfoam.core.grid._transform import (
    IDENTITY_TRANSFORMATION,
    Transformation,
)
from gridfoam.core.grid.axis_geometry import (
    AxisIntersections,
    AxisWallGeometry,
    ImmersedFaces,
)
from gridfoam.core.grid.cache import GridDerivedCache
from gridfoam.core.grid.collapse import (
    CollapseMap,
    collapse_axis,
    has_internal_faces_along,
)
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.core.grid.internal_faces import InternalFaces
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import BoundaryKind, DomainBoundaryPatch, FaceSide
from gridfoam.utils.safe import safe_unit_vector


@final
class AxisProjectedGrid(IGrid):
    """Axis-projected grid with immersed owner and neighbour boundary sides."""

    def __init__(
        self,
        walls: AxisWallGeometry,
        internal: InternalFaces,
        patches: dict[PatchName, tuple[PatchFaces, ...]],
    ):
        self.wall_geometry = walls
        self._domain_bnd_Sf = self.background.active_domain_areas()
        self._internal = internal
        self._patches = patches
        self._cache = GridDerivedCache()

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
        walls = AxisWallGeometry.from_fluxel(
            fluxel_mesh,
            dtype=dtype,
            device=device,
            transformation=transformation,
        )
        cuts = walls.intersections
        return cls.from_parts(cuts.background, cuts, walls)

    @classmethod
    def from_parts(
        cls,
        background: FluxelGeometry,
        intersections: AxisIntersections,
        wall_geometry: AxisWallGeometry,
    ) -> AxisProjectedGrid:
        """Build a fresh evaluation grid with fixed cut topology.

        Parameters
        ----------
        background : FluxelGeometry
            Original cell and face order, including the cut faces.
        intersections : AxisIntersections
            Discrete selections on this background.
        wall_geometry : AxisWallGeometry
            Distances and normals in the selected order on both sides.

        Returns
        -------
        AxisProjectedGrid
            Grid with fresh patch geometry and empty derived caches.
        """
        wall_geometry.validate_for(background, intersections)
        mask = intersections.is_immersed
        internal = InternalFaces.from_geometry(background, is_immersed=mask)
        patches = background.domain_patches()
        patches.update(_immersed_patches(wall_geometry))
        return cls(wall_geometry, internal, patches)

    def with_wall_geometry(self, walls: AxisWallGeometry) -> AxisProjectedGrid:
        """Rebuild wall patches while preserving the cut order and background.

        Parameters
        ----------
        walls : AxisWallGeometry
            New distances and normals for this intersection snapshot.

        Returns
        -------
        AxisProjectedGrid
            An independent grid with fresh derived caches.
        """
        return AxisProjectedGrid.from_parts(
            self.background, self.intersections, walls
        )

    @property
    def intersections(self) -> AxisIntersections:
        """Face selection and patch identifiers for the current walls."""
        return self.wall_geometry.intersections

    @property
    def background(self) -> FluxelGeometry:
        """Geometry of all cells and faces before applying the cut mask."""
        return self.intersections.background

    @property
    def dtype(self) -> torch.dtype:
        return self.background.dtype

    @property
    def device(self) -> torch.device:
        return self.background.device

    @property
    def internal(self) -> InternalFaces:
        return self._internal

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
        geometry = replace(
            grid.background,
            empty_patches=grid.background.empty_patches.union(empty_patch_set),
        )
        patches = dict(grid._patches)
        patches.update(geometry.domain_patches())
        cuts = replace(grid.intersections, background=geometry)
        walls = replace(grid.wall_geometry, intersections=cuts)
        return AxisProjectedGrid(walls, grid._internal, patches)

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
            if not has_internal_faces_along(grid.background, axis):
                continue
            grid = grid._collapsed(axis)
        return grid

    def _collapsed(self, axis: int) -> AxisProjectedGrid:
        """Grid with the stacks along ``axis`` merged."""
        result = collapse_axis(self.background, self.is_immersed, axis)
        step = result.mapping
        mapping = (
            step if self.collapse_map is None else self.collapse_map.then(step)
        )
        walls = AxisWallGeometry.from_faces(
            result.geometry,
            result.is_immersed,
            self.owner_side_face.select(step.immersed_faces),
            self.neighbour_side_face.select(step.immersed_faces),
            self.intersections.patch_name_to_id,
            self.transformation,
            mapping,
        )
        return AxisProjectedGrid.from_parts(
            result.geometry, walls.intersections, walls
        )

    @property
    def collapse_map(self) -> CollapseMap | None:
        """Map from the Fluxel mesh to this grid, or ``None``.

        ``None`` when the cells and faces are the Fluxel ones.  After
        ``collapse_empty_axes`` it records where every Fluxel cell and
        face went; output uses it to save the merged mesh.
        """
        return self.intersections.collapse_map

    @property
    def num_cells(self) -> int:
        return self.background.num_cells

    @property
    def num_internal_faces(self) -> int:
        return self.background.num_internal_faces

    @property
    def owner(self) -> Int[Tensor, " F"]:
        return self.background.owner

    @property
    def neighbour(self) -> Int[Tensor, " F"]:
        return self.background.neighbour

    @property
    def cell_centers(self) -> Float[Tensor, " C 3"]:
        return self.background.cell_centers

    @property
    def cell_volumes(self) -> Float[Tensor, " C"]:
        return self.background.cell_volumes

    @property
    def face_centers(self) -> Float[Tensor, " F 3"]:
        return self.background.face_centers

    @property
    def Sf(self) -> Float[Tensor, " F 3"]:
        return self.background.Sf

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
        walls = AxisWallGeometry.from_faces(
            self.background.to(device, non_blocking=non_blocking),
            self.is_immersed.to(device, non_blocking=non_blocking),
            self.owner_side_face.to(device, non_blocking=non_blocking),
            self.neighbour_side_face.to(device, non_blocking=non_blocking),
            self.intersections.patch_name_to_id,
            self.transformation,
            None
            if self.collapse_map is None
            else self.collapse_map.to(device, non_blocking=non_blocking),
        )
        return AxisProjectedGrid(
            walls, self._internal.to(device, non_blocking=non_blocking), patches
        )

    @property
    def packed_face_rows(self) -> int:
        return (
            self._internal.num_single_faces
            + self.background.num_domain_bnd_faces
            + 2 * self.wall_geometry.owner.dist.numel()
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
                return self.background.domain_bnd_owner
            case BoundaryKind.IMMERSED:
                match side:
                    case FaceSide.OWNER:
                        return self.owner[self.is_immersed]
                    case FaceSide.NEIGHBOUR:
                        return self.neighbour[self.is_immersed]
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
                return self._domain_bnd_Sf
            case BoundaryKind.IMMERSED:
                immersed_sf = self.Sf[self.is_immersed]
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
                return self.background.num_domain_bnd_faces
            case BoundaryKind.IMMERSED:
                return self.wall_geometry.owner.dist.numel()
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
                self.background.domain_bnd_face_centers
                - self.cell_centers[self.background.domain_bnd_owner]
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
            return self.background.domain_bnd_face_centers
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
        return self.intersections.is_immersed

    @property
    def owner_side_face(self) -> ImmersedFaces:
        """Immersed geometry on the owner side of each cut face."""
        return self.wall_geometry.owner_faces

    @property
    def neighbour_side_face(self) -> ImmersedFaces:
        """Immersed geometry on the neighbour side of each cut face."""
        return self.wall_geometry.neighbour_faces

    @property
    def transformation(self) -> Transformation:
        """Rigid motion of the immersed surface."""
        return self.intersections.transformation


_AXIS_PATCHES = (
    (DomainBoundaryPatch.X_MINUS, DomainBoundaryPatch.X_PLUS),
    (DomainBoundaryPatch.Y_MINUS, DomainBoundaryPatch.Y_PLUS),
    (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS),
)


@dataclass(frozen=True)
class _CutSide:
    """Oriented cell and face geometry shared by every patch on one side."""

    faces: ImmersedFaces
    cells: Int[Tensor, " Fi"]
    area: Float[Tensor, " Fi 3"]
    direction: Float[Tensor, " Fi 3"]
    half_width: Float[Tensor, " Fi"]

    def patch(self, name: PatchName, patch_id: int) -> PatchFaces | None:
        faces = self.faces
        selected = faces.patch_id == patch_id
        if not selected.any():
            return None
        return PatchFaces.from_axis_projected_patch(
            name=name,
            side=faces.side,
            mask=selected,
            adj_cells=self.cells[selected],
            d_vec=faces.dist[selected, None] * self.direction[selected],
            Sf=self.area[selected],
            near_boundary=faces.is_near[selected],
            anchor_id=faces.anchor_id[selected],
            wall_normal=faces.wall_normal[selected],
            half_width=self.half_width[selected],
        )


def _immersed_patches(
    walls: AxisWallGeometry,
) -> dict[PatchName, tuple[PatchFaces, ...]]:
    """Build owner and neighbour patches with opposite face orientations."""
    cuts = walls.intersections
    geometry, mask = cuts.background, cuts.is_immersed
    if not mask.any():
        return {}
    area = geometry.Sf[mask]
    unit_area = area / torch.linalg.vector_norm(area, dim=1, keepdim=True)
    centers = geometry.face_centers[mask]

    def side(faces: ImmersedFaces, cells: Tensor, sign: int) -> _CutSide:
        offset = centers - geometry.cell_centers[cells]
        half_width = (offset * unit_area).sum(dim=1).abs()
        return _CutSide(faces, cells, area * sign, unit_area * sign, half_width)

    sides = (
        side(walls.owner_faces, geometry.owner[mask], 1),
        side(walls.neighbour_faces, geometry.neighbour[mask], -1),
    )
    patches: dict[PatchName, tuple[PatchFaces, ...]] = {}
    for name, patch_id in cuts.patch_name_to_id.items():
        blocks = []
        for block in sides:
            patch = block.patch(name, patch_id)
            if patch is not None:
                blocks.append(patch)
        patches[name] = tuple(blocks)
    return patches
