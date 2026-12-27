"""Wall-patch discovery and static cell wall distance."""

from __future__ import annotations

import heapq
import logging
import math
import time
from collections.abc import Iterable, Mapping

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.field_names import FieldName

logger = logging.getLogger(__name__)


def wall_patch_names(
    fields: Mapping[FieldName, CellField],
) -> frozenset[PatchName]:
    """Patch names whose condition sets ``marks_wall``.

    Parameters
    ----------
    fields : mapping of FieldName to CellField
        Case fields after their boundary configurations were built.

    Returns
    -------
    frozenset of PatchName
        Union of wall patch names across the fields.
    """
    names: set[PatchName] = set()
    for field in fields.values():
        if field.boundary is None:
            continue
        for name, condition in field.boundary.patches.items():
            if condition.marks_wall:
                names.add(name)
    return frozenset(names)


def wall_distance(
    grid: IGrid, patches: Iterable[PatchName]
) -> Float[Tensor, " C"]:
    """Propagate wall origins over connected fluid cells (meshWave).

    Each wall face supplies an origin on the wall. Immersed faces use
    the normal projection of their adjacent cell center, consistent with
    :meth:`PatchFaces.wall_law_distance`; domain faces use their boundary
    point. Neighbours compare Euclidean distances to the propagated
    origin, rather than accumulating graph-edge lengths. Immersed faces
    are excluded from the connectivity, so origins cannot pass through
    walls into another component.

    This is a face-sampled mesh wave, not an exact nearest-triangle query.
    Planar sampling error decreases with grid refinement. In non-convex
    components, retaining only the closest origin per cell can discard
    an origin needed farther downstream; no general exactness guarantee
    is implied. A projected seed also uses the local triangle plane,
    without testing whether its footpoint lies inside that triangle.
    The geometry is static and is not part of differentiable variables.

    Parameters
    ----------
    grid : IGrid
        Domain or axis-projected grid.
    patches : iterable of PatchName
        Wall patch names.

    Returns
    -------
    Tensor
        Positive distance for every cell, shape ``(cells,)``. Exact zeros
        are replaced by ``finfo.eps`` so a reciprocal wall distance stays
        finite. Positive distances are retained without clipping.
    """
    names = tuple(sorted(patches, key=str))
    logger.info(
        "Computing wall distance on %d cells, patches %s",
        grid.num_cells,
        ", ".join(map(str, names)) or "(none)",
    )
    started = time.perf_counter()
    seeds = _wall_seeds(grid, names)
    centers = grid.cell_centers.detach().cpu().tolist()
    values = _propagate(centers, _fluid_adjacency(grid), seeds)
    if any(not math.isfinite(value) for value in values):
        raise ValueError("wall patches do not reach every grid component")
    distance = grid.cell_centers.new_tensor(values)
    logger.info(
        "Wall distance computed (%.2f s)", time.perf_counter() - started
    )
    zero_distance = torch.finfo(distance.dtype).eps
    return torch.where(distance == 0, zero_distance, distance)


type _WallSeed = tuple[int, float, list[float]]
"""Adjacent cell, wall-normal distance and projected origin."""


def _wall_seeds(grid: IGrid, names: Iterable[PatchName]) -> list[_WallSeed]:
    """Project the adjacent cell center onto each selected wall face."""
    seeds: list[_WallSeed] = []
    for name in names:
        if name not in grid.patches:
            raise ValueError(f"wall patch {name!r} is not on the grid")
        for patch in grid.patches[name]:
            cells = patch.adj_cells.detach().cpu().tolist()
            distances = patch.wall_law_distance.detach().cpu().tolist()
            normal = patch.wall_normal
            offset = (patch.d_vec * normal).sum(dim=-1, keepdim=True) * normal
            points = (
                (grid.cell_centers[patch.adj_cells] + offset)
                .detach()
                .cpu()
                .tolist()
            )
            seeds.extend(zip(cells, distances, points, strict=True))
    if not seeds:
        raise ValueError("a wall-distance model needs at least one wall face")
    return seeds


def _fluid_adjacency(grid: IGrid) -> list[list[int]]:
    """Connect cells only across fluid faces, never across immersed walls."""
    owner = grid.internal.owner_s.detach().cpu().tolist()
    neighbour = grid.internal.neighbour_s.detach().cpu().tolist()
    adjacency: list[list[int]] = [[] for _ in range(grid.num_cells)]
    for left, right in zip(owner, neighbour, strict=True):
        adjacency[left].append(right)
        adjacency[right].append(left)
    return adjacency


def _propagate(
    centers: list[list[float]],
    adjacency: list[list[int]],
    seeds: list[_WallSeed],
) -> list[float]:
    """Propagate nearest origins in increasing Euclidean distance order."""
    values = [float("inf")] * len(centers)
    nearest = [-1] * len(centers)
    queue: list[tuple[float, int, int]] = []
    for origin, (cell, distance, _) in enumerate(seeds):
        if distance < values[cell]:
            values[cell] = distance
            nearest[cell] = origin
        # Every seed gets an initial propagation, even when another wall
        # is closer to the same corner cell. It may win in a neighbour.
        queue.append((distance, cell, origin))
    # A single-origin wave depends on visit order. Keep nearest-first
    # propagation; replacing the heap with FIFO changes the distance field.
    heapq.heapify(queue)
    while queue:
        _, cell, origin = heapq.heappop(queue)
        seed_cell, _, point = seeds[origin]
        if cell != seed_cell and origin != nearest[cell]:
            continue
        for adjacent in adjacency[cell]:
            # Its seed already has this wall-normal distance or a smaller
            # one. Do not recompute it from a potentially rounded origin.
            if adjacent == seed_cell:
                continue
            candidate = math.dist(centers[adjacent], point)
            if candidate < values[adjacent]:
                values[adjacent] = candidate
                nearest[adjacent] = origin
                heapq.heappush(queue, (candidate, adjacent, origin))
    return values
