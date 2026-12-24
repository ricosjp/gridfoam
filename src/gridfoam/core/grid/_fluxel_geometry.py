from __future__ import annotations

from dataclasses import dataclass, replace
from typing import assert_never

import numpy as np
import torch
from fluxel import ICfdMesh
from jaxtyping import Float, Int
from torch import Tensor

from gridfoam.core.grid._array_convert import to_float, to_index
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import (
    CoordinateSystem,
    DomainBoundaryPatch,
)


@dataclass(frozen=True)
class FluxelGeometry:
    """Geometry tensors shared by every immersed-boundary variant.

    ``device`` is the actual tensor device, including the CUDA index.

    Attributes
    ----------
    dtype : torch.dtype
        Data type of the tensors.
    device : torch.device
        Device of the tensors.
    owner : torch.Tensor
        Owner cell indices for faces including immersed, shape ``[F]``.
    neighbour : torch.Tensor
        Neighbour cell indices for faces including immersed, shape ``[F]``.
    axis : torch.Tensor
        Axis of the internal faces, shape ``[F]``.
    domain_bnd_owner : torch.Tensor
        Owner cell indices for domain-boundary faces, shape ``[Fd]``.
    domain_bnd_dir_id : torch.Tensor
        Direction ID of the domain-boundary faces, shape ``[Fd]``.
    cell_centers : torch.Tensor
        Cell centers, shape ``[C, 3]``.
    cell_volumes : torch.Tensor
        Cell volumes, shape ``[C]``.
    cell_levels : torch.Tensor
        Cell levels, shape ``[C]``.
    face_centers : torch.Tensor
        Face centers, shape ``[F, 3]``.
    Sf : torch.Tensor
        Owner to neighbour area vector, shape ``[F, 3]``.
    domain_bnd_face_centers : torch.Tensor
        Domain-boundary face centers, shape ``[Fd, 3]``.
    domain_bnd_Sf : torch.Tensor
        Domain-boundary owner to neighbour area vector, shape ``[Fd, 3]``.
    empty_patches : frozenset of DomainBoundaryPatch
        Domain faces with zero active area but unchanged geometric normals.
    domain_extent : torch.Tensor
        Box size along each world axis, shape ``[3]``.  A face across a
        periodic seam joins cells a domain length apart; this is the
        length its neighbour is shifted by.  Zero on a cylinder, whose
        centers are world points and whose seam needs no shift.
    """

    dtype: torch.dtype
    device: torch.device
    owner: Int[Tensor, " F"]
    neighbour: Int[Tensor, " F"]
    axis: Int[Tensor, " F"]
    domain_bnd_owner: Int[Tensor, " Fd"]
    domain_bnd_dir_id: Int[Tensor, " Fd"]
    cell_centers: Float[Tensor, " C 3"]
    cell_volumes: Float[Tensor, " C"]
    cell_levels: Int[Tensor, " C"]
    face_centers: Float[Tensor, " F 3"]
    Sf: Float[Tensor, " F 3"]
    domain_bnd_face_centers: Float[Tensor, " Fd 3"]
    domain_bnd_Sf: Float[Tensor, " Fd 3"]
    domain_extent: Float[Tensor, " 3"]
    empty_patches: frozenset[DomainBoundaryPatch] = frozenset()

    @classmethod
    def from_fluxel(
        cls,
        fluxel_mesh: ICfdMesh,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> FluxelGeometry:
        """Cell, internal-face and domain-boundary arrays of a fluxel mesh.

        Volumes come from fluxel. On a cylinder the product of ``cell_sizes``
        is not the cell volume.

        Parameters
        ----------
        fluxel_mesh : ICfdMesh
            Fluxel mesh whose geometry arrays are copied.
        dtype : torch.dtype
            Floating-point dtype of the copied geometry.
        device : torch.device
            Device that stores the copied tensors.

        Returns
        -------
        FluxelGeometry
            Copied cell, internal-face, and domain-boundary geometry.

        Raises
        ------
        ValueError
            The mesh coordinate type is not Cartesian or cylindrical.
        """
        coordinate_system = CoordinateSystem.from_coordinate_type(
            fluxel_mesh.coordinate_type
        )
        face_centers = _face_centers(
            coordinate_system,
            fluxel_mesh.internal_faces_min,
            fluxel_mesh.internal_faces_max,
            dtype=dtype,
            device=device,
        )
        # Resolve aliases such as "cuda" to the allocated device once.
        device = face_centers.device
        domain_bnd_face_centers = _face_centers(
            coordinate_system,
            fluxel_mesh.domain_bnd_faces_min,
            fluxel_mesh.domain_bnd_faces_max,
            dtype=dtype,
            device=device,
        )
        if coordinate_system is CoordinateSystem.CARTESIAN:
            corners = np.asarray(fluxel_mesh.cell_corners).reshape(-1, 3)
            extent = corners.max(axis=0) - corners.min(axis=0)
        else:
            extent = np.zeros(3)
        return cls(
            dtype=dtype,
            device=device,
            owner=to_index(fluxel_mesh.internal_faces_owner, device=device),
            neighbour=to_index(
                fluxel_mesh.internal_faces_neighbour, device=device
            ),
            axis=to_index(fluxel_mesh.internal_faces_axis, device=device),
            domain_bnd_owner=to_index(
                fluxel_mesh.domain_bnd_faces_owner, device=device
            ),
            domain_bnd_dir_id=to_index(
                fluxel_mesh.domain_bnd_faces_dir, device=device
            ),
            cell_centers=to_float(
                fluxel_mesh.cell_centers, dtype=dtype, device=device
            ),
            cell_volumes=to_float(
                fluxel_mesh.cell_volumes, dtype=dtype, device=device
            ),
            cell_levels=to_index(fluxel_mesh.cell_levels, device=device),
            face_centers=face_centers,
            Sf=to_float(
                fluxel_mesh.internal_faces_area, dtype=dtype, device=device
            ),
            domain_bnd_face_centers=domain_bnd_face_centers,
            domain_bnd_Sf=to_float(
                fluxel_mesh.domain_bnd_faces_area, dtype=dtype, device=device
            ),
            domain_extent=to_float(extent, dtype=dtype, device=device),
        )

    @property
    def num_cells(self) -> int:
        return self.cell_levels.shape[0]

    @property
    def num_internal_faces(self) -> int:
        return self.owner.shape[0]

    @property
    def num_domain_bnd_faces(self) -> int:
        return self.domain_bnd_owner.shape[0]

    def active_domain_areas(self) -> Float[Tensor, " Fd 3"]:
        """Return boundary areas used by the solver, masking empty patches."""
        if not self.empty_patches:
            return self.domain_bnd_Sf
        mask = torch.zeros_like(self.domain_bnd_dir_id, dtype=torch.bool)
        for patch in self.empty_patches:
            mask |= self.domain_bnd_dir_id == patch.direction_id
        return self.domain_bnd_Sf.masked_fill(mask[:, None], 0)

    def domain_patches(self) -> dict[PatchName, tuple[PatchFaces, ...]]:
        """One patch side per domain-boundary patch."""
        patches: dict[PatchName, tuple[PatchFaces, ...]] = {}
        centers = self.cell_centers
        dir_id = self.domain_bnd_dir_id
        for patch in DomainBoundaryPatch:
            mask = dir_id == patch.direction_id
            adj_cells = self.domain_bnd_owner[mask]
            d_vec = self.domain_bnd_face_centers[mask] - centers[adj_cells]
            Sf = self.domain_bnd_Sf[mask]
            block = PatchFaces.from_domain_patch(
                name=patch, mask=mask, adj_cells=adj_cells, d_vec=d_vec, Sf=Sf
            )
            if patch in self.empty_patches:
                block = replace(
                    block,
                    Sf=torch.zeros_like(Sf),
                    mag_Sf=torch.zeros_like(block.mag_Sf),
                )
            patches[patch] = (block,)
        return patches

    def to(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> FluxelGeometry:
        cell_centers = self.cell_centers.to(device, non_blocking=non_blocking)
        device = cell_centers.device
        return FluxelGeometry(
            dtype=self.dtype,
            device=device,
            owner=self.owner.to(device, non_blocking=non_blocking),
            neighbour=self.neighbour.to(device, non_blocking=non_blocking),
            axis=self.axis.to(device, non_blocking=non_blocking),
            domain_bnd_owner=self.domain_bnd_owner.to(
                device, non_blocking=non_blocking
            ),
            domain_bnd_dir_id=self.domain_bnd_dir_id.to(
                device, non_blocking=non_blocking
            ),
            cell_centers=cell_centers,
            cell_volumes=self.cell_volumes.to(
                device, non_blocking=non_blocking
            ),
            cell_levels=self.cell_levels.to(device, non_blocking=non_blocking),
            face_centers=self.face_centers.to(
                device, non_blocking=non_blocking
            ),
            Sf=self.Sf.to(device, non_blocking=non_blocking),
            domain_bnd_face_centers=self.domain_bnd_face_centers.to(
                device, non_blocking=non_blocking
            ),
            domain_bnd_Sf=self.domain_bnd_Sf.to(
                device, non_blocking=non_blocking
            ),
            empty_patches=self.empty_patches,
            domain_extent=self.domain_extent.to(
                device, non_blocking=non_blocking
            ),
        )


def _face_centers(
    coordinate_system: CoordinateSystem,
    faces_min: Float[np.ndarray, " F 3"],
    faces_max: Float[np.ndarray, " F 3"],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Float[Tensor, " F 3"]:
    # Hanging-node faces: center of the overlap of the two cell boxes.
    match coordinate_system:
        case CoordinateSystem.CARTESIAN:
            return to_float(
                (faces_min + faces_max) / 2, dtype=dtype, device=device
            )
        case CoordinateSystem.CYLINDRICAL:
            mean = to_float(
                (faces_min + faces_max) / 2, dtype=dtype, device=device
            )
            r_m = mean[:, 0]
            t_m = mean[:, 1]
            z_m = mean[:, 2]
            x_m = r_m * torch.cos(t_m)
            y_m = r_m * torch.sin(t_m)
            return torch.stack([x_m, y_m, z_m], dim=-1)
        case _:
            assert_never(coordinate_system)
