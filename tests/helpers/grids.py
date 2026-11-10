"""Cartesian and immersed grids built with the current Fluxel API."""

from __future__ import annotations

from pathlib import Path

import fluxel
import pyvista as pv
import torch

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.meta.enums import DomainBoundaryPatch


def make_grid(
    resolution: tuple[int, int, int] = (4, 4, 1),
    lower: tuple[float, float, float] = (0.0, 0.0, 0.0),
    upper: tuple[float, float, float] = (1.0, 1.0, 0.1),
    *,
    empty: tuple[DomainBoundaryPatch, ...] = (
        DomainBoundaryPatch.Z_MINUS,
        DomainBoundaryPatch.Z_PLUS,
    ),
    target_level: int = 0,
    refinement_regions: list[tuple[tuple[float, float, float], tuple[float, float, float], int]]
    | None = None,
    mesh_path: Path | None = None,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> AxisProjectedGrid:
    """Build an axis-projected grid from a Cartesian box.

    Parameters
    ----------
    resolution : tuple of int
        Root cell counts ``(nx, ny, nz)``.
    lower, upper : tuple of float
        Axis-aligned box corners.
    empty : tuple of DomainBoundaryPatch
        Domain patches whose area vectors are zeroed.
    target_level : int
        Leaf refinement level passed to Fluxel.
    refinement_regions : list, optional
        ``(min, max, level)`` boxes. An empty list leaves the root mesh.
    mesh_path : pathlib.Path, optional
        Immersed surface. ``None`` builds a mesh with no body.
    dtype : torch.dtype
        Floating-point type of the geometry.
    device : torch.device, optional
        Destination device. Defaults to CPU.

    Returns
    -------
    AxisProjectedGrid
        Grid ready for field and operator tests.
    """
    manager = fluxel.FluxelManager(
        fluxel.BoundingBox(lower, upper),
        resolution,
        0,
    )
    built = manager.build_axis_projected_mesh(
        None if mesh_path is None else str(mesh_path),
        target_level,
        [] if refinement_regions is None else refinement_regions,
    )
    grid = AxisProjectedGrid.create(
        built,
        dtype=dtype,
        device=device or torch.device("cpu"),
    )
    return grid.with_empty_patches(empty)


def refined_grid() -> AxisProjectedGrid:
    """Square mesh with one refined box in the lower-left corner."""
    return make_grid(
        resolution=(4, 4, 1),
        upper=(1.0, 1.0, 0.1),
        target_level=1,
        refinement_regions=[((0.0, 0.0, 0.0), (0.5, 0.5, 0.1), 1)],
    )


def refined_3d_grid() -> AxisProjectedGrid:
    """Cube with one refined octant and no empty patches."""
    return make_grid(
        resolution=(4, 4, 4),
        upper=(1.0, 1.0, 1.0),
        empty=(),
        target_level=1,
        refinement_regions=[((0.0, 0.0, 0.0), (0.5, 0.5, 0.5), 1)],
    )


def immersed_plane_grid(
    path: Path, n: int, theta: float, scale: float = 1.0
) -> AxisProjectedGrid:
    """Uniform channel cut by a plane at a fractional cell distance.

    Parameters
    ----------
    path : pathlib.Path
        Directory that receives the temporary STL.
    n : int
        Cells along x.
    theta : float
        Offset of the plane inside the cut cell, in cell widths.
    scale : float
        Length of the channel.

    Returns
    -------
    AxisProjectedGrid
        Grid whose immersed faces come from the saved plane.
    """
    path.mkdir(parents=True, exist_ok=True)
    interface = (0.5 - 0.5 / n + theta / n) * scale
    mesh_path = path / "plane.stl"
    pv.Plane(
        center=(interface, 0.05 * scale, 0.05 * scale),
        direction=(1, 0, 0),
        i_size=scale,
        j_size=scale,
    ).triangulate().save(mesh_path)
    return make_grid(
        resolution=(n, 1, 1),
        upper=(scale, 0.1 * scale, 0.1 * scale),
        empty=(),
        mesh_path=mesh_path,
    )
