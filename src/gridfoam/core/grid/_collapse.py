"""Merge cells stacked along an ``empty`` axis into one-cell-thick columns.

Fluxel refines isotropically, so a refined box in a one-cell-thick 2-D
case is also split along the spanwise (``empty``) axis.  The stacked
cells then carry internal faces along that axis, their centres are
offset from the mid-plane, and an ``empty`` face sits next to an
internal face of non-zero area.  The Gauss gradient of a linear field is
no longer exact and every hanging face picks up a spurious spanwise
offset, so the discretisation stops converging.

This module rebuilds the 2-D mesh OpenFOAM would use: every stack of
cells with the same in-plane footprint becomes one cell spanning the
whole thickness, in-plane faces shared by the same pair of columns are
merged, and faces along the collapsed axis are dropped.  The same maps
turn the Fluxel mesh arrays saved for output into arrays of the merged
mesh, so cell and face snapshots describe the mesh that was solved.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import torch
from jaxtyping import Bool, Int
from torch import Tensor

from gridfoam.core.grid._fluxel_geometry import FluxelGeometry

# In-plane centres are compared after scaling the domain to 2**40 units.
_KEY_RESOLUTION = float(2**40)


@dataclass(frozen=True)
class CollapseMap:
    """Where each Fluxel cell and face went when stacks were merged.

    Attributes
    ----------
    axes : tuple of int
        Collapsed axes, in the order they were collapsed.
    cells : torch.Tensor
        Merged cell of each Fluxel cell, ``[C0]``.
    internal_faces : torch.Tensor
        Merged internal face of each Fluxel internal face, or ``-1`` for a
        face normal to a collapsed axis, ``[F0]``.
    domain_faces : torch.Tensor
        Merged domain-boundary face of each Fluxel one, ``[Fd0]``.
    immersed_faces : torch.Tensor
        For each merged immersed face, the position of the Fluxel
        immersed face whose surface data it keeps, ``[Fi]``.
    """

    axes: tuple[int, ...]
    cells: Int[Tensor, " C0"]
    internal_faces: Int[Tensor, " F0"]
    domain_faces: Int[Tensor, " Fd0"]
    immersed_faces: Int[Tensor, " Fi"]

    def then(self, later: CollapseMap) -> CollapseMap:
        """Compose this map with one applied to the merged mesh.

        Parameters
        ----------
        later : CollapseMap
            Map from this map's merged mesh to a further merged mesh.

        Returns
        -------
        CollapseMap
            Map from the original Fluxel mesh to the final mesh.
        """
        kept = self.internal_faces >= 0
        internal = torch.where(
            kept,
            later.internal_faces[self.internal_faces.clamp_min(0)],
            self.internal_faces,
        )
        return CollapseMap(
            axes=self.axes + later.axes,
            cells=later.cells[self.cells],
            internal_faces=internal,
            domain_faces=later.domain_faces[self.domain_faces],
            immersed_faces=self.immersed_faces[later.immersed_faces],
        )

    def to(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> CollapseMap:
        """Return the map with its index tensors on ``device``.

        Parameters
        ----------
        device : torch.device or str
            Target device.
        non_blocking : bool, optional
            Allow an asynchronous copy when the tensors support it.

        Returns
        -------
        CollapseMap
            The same map on ``device``.
        """
        return CollapseMap(
            axes=self.axes,
            cells=self.cells.to(device, non_blocking=non_blocking),
            internal_faces=self.internal_faces.to(
                device, non_blocking=non_blocking
            ),
            domain_faces=self.domain_faces.to(
                device, non_blocking=non_blocking
            ),
            immersed_faces=self.immersed_faces.to(
                device, non_blocking=non_blocking
            ),
        )


@dataclass(frozen=True)
class CollapsedGeometry:
    """Result of merging the stacks along one axis.

    Attributes
    ----------
    geometry : FluxelGeometry
        Geometry of the merged columns and faces.
    is_immersed : torch.Tensor
        Immersed flag of each merged internal face, ``[F]``.
    mapping : CollapseMap
        Where each cell and face of the input geometry went.
    """

    geometry: FluxelGeometry
    is_immersed: Bool[Tensor, " F"]
    mapping: CollapseMap


def has_internal_faces_along(geometry: FluxelGeometry, axis: int) -> bool:
    """Whether any internal face is normal to ``axis``.

    Parameters
    ----------
    geometry : FluxelGeometry
        Mesh geometry.
    axis : int
        Coordinate axis ``0``, ``1`` or ``2``.

    Returns
    -------
    bool
        ``True`` when the mesh has more than one cell along ``axis``
        somewhere.
    """
    return bool((geometry.axis == axis).any())


def collapse_axis(
    geometry: FluxelGeometry,
    is_immersed: Bool[Tensor, " F"],
    axis: int,
) -> CollapsedGeometry:
    """Merge every stack of cells along ``axis`` into one cell.

    Parameters
    ----------
    geometry : FluxelGeometry
        Geometry with internal faces normal to ``axis``.
    is_immersed : torch.Tensor
        Immersed flag of each internal face, ``[F]``.
    axis : int
        Axis whose two domain patches are ``empty``.

    Returns
    -------
    CollapsedGeometry
        Merged geometry and the maps back to the original mesh.

    Raises
    ------
    ValueError
        The refinement level changes along ``axis`` inside a stack, or an
        immersed surface cuts a face normal to ``axis``.  Such a mesh is
        not the extrusion of a 2-D mesh.
    """
    along = geometry.axis == axis
    column = _columns(geometry, axis)
    num_columns = int(column.max()) + 1 if column.numel() else 0
    owner, neighbour = geometry.owner, geometry.neighbour

    if bool((column[owner[along]] != column[neighbour[along]]).any()):
        raise ValueError(
            "the refinement level varies along the empty direction; "
            "a one-cell-thick case needs refinement regions that span the "
            "whole thickness and extruded surfaces whose end caps lie "
            "outside the front and back patches"
        )
    if bool(is_immersed[along].any()):
        raise ValueError(
            "the immersed surface cuts faces normal to the empty direction; "
            "a one-cell-thick case needs a surface extruded through the "
            "whole thickness"
        )
    _require_one_face_per_side(geometry, column, num_columns, axis)

    cells = _merge_cells(geometry, column, num_columns)

    keep = torch.nonzero(~along, as_tuple=True)[0]
    face_group, num_faces = _group_pairs(
        column[owner[keep]], column[neighbour[keep]], num_columns
    )
    first = _first_member(face_group, num_faces, keep)
    merged_immersed = is_immersed[first]
    counts = _count(face_group, num_faces, is_immersed.device)
    immersed_counts = _count(
        face_group[is_immersed[keep]], num_faces, is_immersed.device
    )
    mixed = (immersed_counts != 0) & (immersed_counts != counts)
    if bool(mixed.any()):
        raise ValueError(
            "the immersed surface cuts only part of a stack of faces; "
            "a one-cell-thick case needs a surface extruded through the "
            "whole thickness"
        )
    face_Sf, face_centers = _merge_faces(
        geometry.Sf[keep], geometry.face_centers[keep], face_group, num_faces
    )

    domain_key = column[geometry.domain_bnd_owner] * 6 + (
        geometry.domain_bnd_dir_id
    )
    domain_group, num_domain = _group_keys(domain_key)
    domain_first = _first_member(
        domain_group,
        num_domain,
        torch.arange(domain_key.shape[0], device=domain_key.device),
    )
    domain_Sf, domain_centers = _merge_faces(
        geometry.domain_bnd_Sf,
        geometry.domain_bnd_face_centers,
        domain_group,
        num_domain,
    )

    immersed_rank = torch.cumsum(is_immersed.to(torch.long), dim=0) - 1
    internal_faces = torch.full_like(owner, -1).index_copy(0, keep, face_group)
    merged = replace(
        geometry,
        owner=column[owner[first]],
        neighbour=column[neighbour[first]],
        axis=geometry.axis[first],
        domain_bnd_owner=column[geometry.domain_bnd_owner[domain_first]],
        domain_bnd_dir_id=geometry.domain_bnd_dir_id[domain_first],
        cell_centers=cells[0],
        cell_volumes=cells[1],
        cell_levels=cells[2],
        face_centers=face_centers,
        Sf=face_Sf,
        domain_bnd_face_centers=domain_centers,
        domain_bnd_Sf=domain_Sf,
    )
    return CollapsedGeometry(
        geometry=merged,
        is_immersed=merged_immersed,
        mapping=CollapseMap(
            axes=(axis,),
            cells=column,
            internal_faces=internal_faces,
            domain_faces=domain_group,
            immersed_faces=immersed_rank[first[merged_immersed]],
        ),
    )


def collapse_mesh_arrays(
    arrays: Mapping[str, np.ndarray], mapping: CollapseMap
) -> dict[str, np.ndarray]:
    """Rewrite saved Fluxel mesh arrays for the merged mesh.

    ``arrays`` holds the ``ICfdMesh`` attributes under their names and the
    ``ApIbmFaceData`` attributes as ``ap.<name>``, as in a grid snapshot.
    The result uses the same names and the cell and face order of the
    merged grid, so readers of grid snapshots need no special case.
    Extensive quantities (volumes, sizes along a collapsed axis, areas)
    are summed; boxes are united; per-face labels are taken from the
    first member; cell centres and centroids are volume-weighted.

    Parameters
    ----------
    arrays : Mapping[str, np.ndarray]
        Arrays of the Fluxel mesh the grid was built from.
    mapping : CollapseMap
        Map from that Fluxel mesh to the merged grid.

    Returns
    -------
    dict[str, np.ndarray]
        Arrays of the merged mesh.  Unknown names are dropped.
    """
    cells = mapping.cells.detach().cpu().numpy()
    internal = mapping.internal_faces.detach().cpu().numpy()
    domain = mapping.domain_faces.detach().cpu().numpy()
    immersed = mapping.immersed_faces.detach().cpu().numpy()
    kept = np.flatnonzero(internal >= 0)
    internal_group = internal[kept]

    out: dict[str, np.ndarray] = {}
    volumes = np.asarray(arrays["cell_volumes"])
    merged_volumes = _np_sum(volumes, cells)
    out["cell_volumes"] = merged_volumes
    for name in ("cell_centers", "cell_centroids"):
        moment = _np_sum(np.asarray(arrays[name]) * volumes[:, None], cells)
        out[name] = moment / merged_volumes[:, None]
    out["cell_levels"] = _np_first(np.asarray(arrays["cell_levels"]), cells)
    corners = _merged_corners(
        np.asarray(arrays["cell_corners"]), cells, mapping.axes
    )
    out["cell_corners"] = corners
    sizes = _np_first(np.asarray(arrays["cell_sizes"]), cells)
    for axis in mapping.axes:
        sizes[:, axis] = np.ptp(corners[:, :, axis], axis=1)
    out["cell_sizes"] = sizes

    for name in ("internal_faces_owner", "internal_faces_neighbour"):
        out[name] = cells[
            _np_first(np.asarray(arrays[name])[kept], internal_group)
        ]
    for name in ("internal_faces_axis", "internal_faces_winding"):
        out[name] = _np_first(np.asarray(arrays[name])[kept], internal_group)
    out["internal_faces_area"] = _np_sum(
        np.asarray(arrays["internal_faces_area"])[kept], internal_group
    )
    out["internal_faces_min"] = _np_reduce(
        np.minimum,
        np.asarray(arrays["internal_faces_min"])[kept],
        internal_group,
    )
    out["internal_faces_max"] = _np_reduce(
        np.maximum,
        np.asarray(arrays["internal_faces_max"])[kept],
        internal_group,
    )

    out["domain_bnd_faces_owner"] = cells[
        _np_first(np.asarray(arrays["domain_bnd_faces_owner"]), domain)
    ]
    out["domain_bnd_faces_dir"] = _np_first(
        np.asarray(arrays["domain_bnd_faces_dir"]), domain
    )
    out["domain_bnd_faces_area"] = _np_sum(
        np.asarray(arrays["domain_bnd_faces_area"]), domain
    )
    out["domain_bnd_faces_min"] = _np_reduce(
        np.minimum, np.asarray(arrays["domain_bnd_faces_min"]), domain
    )
    out["domain_bnd_faces_max"] = _np_reduce(
        np.maximum, np.asarray(arrays["domain_bnd_faces_max"]), domain
    )

    for name, values in arrays.items():
        if not name.startswith("ap."):
            continue
        values = np.asarray(values)
        if name == "ap.is_immersed_face":
            out[name] = _np_first(values[kept], internal_group)
        else:
            # Compressed per-cut-face arrays follow the immersed order.
            out[name] = values[immersed]
    return out


def _np_sum(values: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Sum the rows of ``values`` per group."""
    num = int(group.max()) + 1 if group.size else 0
    out = np.zeros((num, *values.shape[1:]), dtype=values.dtype)
    np.add.at(out, group, values)
    return out


def _np_first(values: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Take the row of the first member of each group."""
    num = int(group.max()) + 1 if group.size else 0
    first = np.full(num, group.size, dtype=np.int64)
    np.minimum.at(first, group, np.arange(group.size))
    return values[first].copy()


def _np_reduce(
    ufunc: np.ufunc, values: np.ndarray, group: np.ndarray
) -> np.ndarray:
    """Reduce the rows of ``values`` per group with ``ufunc``."""
    out = _np_first(values, group)
    ufunc.at(out, group, values)
    return out


def _merged_corners(
    corners: np.ndarray, cells: np.ndarray, axes: tuple[int, ...]
) -> np.ndarray:
    """Hexahedron corners of each merged cell.

    Corners keep the in-plane coordinates of the first member and move to
    the lowest or highest coordinate of the stack along each collapsed
    axis, depending on which side of the member they lie.
    """
    merged = _np_first(corners, cells)
    for axis in axes:
        low = np.full(merged.shape[0], np.inf)
        high = np.full(merged.shape[0], -np.inf)
        np.minimum.at(low, cells, corners[:, :, axis].min(axis=1))
        np.maximum.at(high, cells, corners[:, :, axis].max(axis=1))
        coordinate = merged[:, :, axis]
        lower_side = coordinate <= coordinate.min(axis=1, keepdims=True)
        merged[:, :, axis] = np.where(lower_side, low[:, None], high[:, None])
    return merged


def _columns(geometry: FluxelGeometry, axis: int) -> Int[Tensor, " C"]:
    """Column index of each cell: same level and same in-plane centre."""
    plane = [index for index in range(3) if index != axis]
    centers = geometry.cell_centers[:, plane].to(torch.float64)
    lower = centers.min(dim=0).values
    # One length for every axis: an axis already collapsed has no spread,
    # and scaling by its own extent would magnify round-off into keys.
    boundary = geometry.domain_bnd_face_centers.to(torch.float64)
    size = float(
        (boundary.max(dim=0).values - boundary.min(dim=0).values).max()
    )
    scaled = torch.round((centers - lower) / size * _KEY_RESOLUTION)
    key = torch.cat(
        [geometry.cell_levels[:, None].to(torch.int64), scaled.to(torch.int64)],
        dim=1,
    )
    _, column = torch.unique(key, dim=0, return_inverse=True)
    return column


def _require_one_face_per_side(
    geometry: FluxelGeometry,
    column: Int[Tensor, " C"],
    num_columns: int,
    axis: int,
) -> None:
    """Each column must touch both ``axis`` patches exactly once.

    Together with the same-column check on the faces normal to ``axis``
    this proves that every column is a complete stack from one patch to
    the other.
    """
    for direction in (2 * axis, 2 * axis + 1):
        on_side = geometry.domain_bnd_dir_id == direction
        touches = _count(
            column[geometry.domain_bnd_owner[on_side]],
            num_columns,
            column.device,
        )
        if bool((touches != 1).any()):
            raise ValueError(
                "the refinement level varies along the empty direction; "
                "a one-cell-thick case needs refinement regions that span "
                "the whole thickness and extruded surfaces whose end caps "
                "lie outside the front and back patches"
            )


def _merge_cells(
    geometry: FluxelGeometry,
    column: Int[Tensor, " C"],
    num_columns: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Volume, volume-weighted centre and level of each column.

    The stack is symmetric about the mid-plane, so the weighted centre
    lies on it.
    """
    volumes = geometry.cell_volumes
    total = volumes.new_zeros(num_columns).index_add(0, column, volumes)
    moment = geometry.cell_centers.new_zeros(num_columns, 3).index_add(
        0, column, geometry.cell_centers * volumes[:, None]
    )
    centers = moment / total[:, None]
    levels = geometry.cell_levels.new_zeros(num_columns).index_copy(
        0, column, geometry.cell_levels
    )
    return centers, total, levels


def _group_pairs(
    owner: Int[Tensor, " F"], neighbour: Int[Tensor, " F"], num_cells: int
) -> tuple[Int[Tensor, " F"], int]:
    """Group faces by their ``(owner, neighbour)`` column pair."""
    return _group_keys(owner * num_cells + neighbour)


def _group_keys(key: Int[Tensor, " N"]) -> tuple[Int[Tensor, " N"], int]:
    """Dense group index of each key, groups ordered by first occurrence."""
    if key.numel() == 0:
        return key, 0
    unique, inverse = torch.unique(key, return_inverse=True)
    positions = torch.arange(key.shape[0], device=key.device)
    first = torch.full(
        (unique.shape[0],), key.shape[0], dtype=torch.long, device=key.device
    ).scatter_reduce(0, inverse, positions, reduce="amin")
    order = torch.argsort(first)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(order.shape[0], device=key.device)
    return rank[inverse], int(unique.shape[0])


def _first_member(
    group: Int[Tensor, " N"], num_groups: int, original: Int[Tensor, " N"]
) -> Int[Tensor, " G"]:
    """Original index of the first member of each group."""
    return torch.full(
        (num_groups,),
        torch.iinfo(torch.long).max,
        dtype=torch.long,
        device=group.device,
    ).scatter_reduce(0, group, original, reduce="amin")


def _count(
    group: Int[Tensor, " N"], num_groups: int, device: torch.device
) -> Int[Tensor, " G"]:
    """Count the members of each group."""
    return torch.zeros(num_groups, dtype=torch.long, device=device).index_add(
        0, group, torch.ones_like(group)
    )


def _merge_faces(
    Sf: Tensor, centers: Tensor, group: Int[Tensor, " N"], num_groups: int
) -> tuple[Tensor, Tensor]:
    """Sum the area vectors and area-weight the centres of each group."""
    area = torch.linalg.vector_norm(Sf, dim=1)
    merged_Sf = Sf.new_zeros(num_groups, 3).index_add(0, group, Sf)
    weight = area.new_zeros(num_groups).index_add(0, group, area)
    moment = centers.new_zeros(num_groups, 3).index_add(
        0, group, centers * area[:, None]
    )
    count = area.new_zeros(num_groups).index_add(
        0, group, torch.ones_like(area)
    )
    plain = centers.new_zeros(num_groups, 3).index_add(0, group, centers)
    # Zero-area groups (never expected) fall back to the plain mean.
    safe = weight > 0
    merged_centers = torch.where(
        safe[:, None],
        moment / weight.clamp_min(torch.finfo(area.dtype).tiny)[:, None],
        plain / count[:, None],
    )
    return merged_Sf, merged_centers
