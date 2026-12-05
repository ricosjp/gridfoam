"""Pair agglomeration, Galerkin matrices and cached GAMG restriction maps.

``faceAreaPair`` weights faces by the perturbed area vector
``|Sf / sqrt(|Sf|) * (1, 1.01, 1.02)|``; ``algebraicPair`` uses
``max(|upper|, |lower|)``. Pairing stops before the next level falls below
``nCellsInCoarsestLevel``. ``mergeLevels`` composes successive pairings.

``cacheAgglomeration`` stores pair-level maps on the grid. Subsequent
solves rebuild coarse coefficients from the current matrix while reusing
those maps. V-cycle execution and coarse solves live in
:mod:`gridfoam.linalg.gamg` and do not participate in hierarchy construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Float, Int
from torch import Tensor

from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.ldu import GridFaceOrder, LduSystem
from gridfoam.meta.config.fvsolution import GamgControls
from gridfoam.meta.enums import AgglomeratorType

_MAX_LEVELS = 50


@dataclass(frozen=True)
class CachedAgglomeration:
    """Pair-level restriction maps stored on the grid."""

    key: tuple[AgglomeratorType, int, int, int, int]
    parents: tuple[Int[Tensor, " _"], ...]


def build_levels(
    system: LduSystem, matrix: FvMatrix, gamg: GamgControls
) -> tuple[list[LduSystem], list[Int[Tensor, " _"]]]:
    """Agglomerate ``system`` until the coarsest-size test fails.

    With ``cacheAgglomeration``, pair-level maps already stored on the
    grid are reused and only the Galerkin matrices are rebuilt.

    Parameters
    ----------
    system : LduSystem
        Fine scalar matrix to agglomerate.
    matrix : FvMatrix
        Field matrix whose grid may store restriction maps.
    gamg : GamgControls
        Agglomerator, coarsest-cell target, merge, and cache switch.

    Returns
    -------
    levels : list of LduSystem
        Fine matrix followed by the coarse Galerkin matrices.
    maps : list of Tensor
        Parent map between successive stored levels.

    Raises
    ------
    ValueError
        A new agglomeration stops before any coarse level exists.
    """
    threshold, merge = _coarsen_controls(gamg, system.n_cells)
    key = (
        gamg.agglomerator,
        threshold,
        merge,
        system.n_cells,
        system.n_faces,
    )
    cached = matrix.grid.cache.gamg_agglomeration
    if gamg.cache_agglomeration and cached is not None and cached.key == key:
        levels, maps = _rebuild_from_cache(system, cached.parents, merge)
    else:
        levels, maps, parents = _agglomerate(
            system, matrix, gamg.agglomerator, threshold, merge
        )
        stored = (
            CachedAgglomeration(key, parents)
            if gamg.cache_agglomeration
            else None
        )
        matrix.grid.cache.cache_gamg_agglomeration(stored)
    return levels, maps


def _coarsen_controls(gamg: GamgControls, n_cells: int) -> tuple[int, int]:
    """``nCellsInCoarsestLevel`` and ``mergeLevels``, with OpenFOAM defaults.

    The coarsest-cell target is at most half the fine-grid cell count,
    and at least one.  Pair agglomeration uses that limit at every level.
    """
    requested = (
        10
        if gamg.n_cells_in_coarsest_level is None
        else gamg.n_cells_in_coarsest_level
    )
    threshold = max(1, min(n_cells // 2, requested))
    merge = 1 if gamg.merge_levels is None else gamg.merge_levels
    return threshold, merge


def _agglomerate(
    system: LduSystem,
    matrix: FvMatrix,
    agglomerator: AgglomeratorType,
    threshold: int,
    merge: int,
) -> tuple[
    list[LduSystem],
    list[Int[Tensor, " _"]],
    tuple[Int[Tensor, " _"], ...],
]:
    """Pair until the coarsest-size test fails."""
    weights = _initial_weights(system, matrix, agglomerator)
    current = system
    forward = True
    n_pairs = 0
    levels = [system]
    maps: list[Int[Tensor, " _"]] = []
    parents: list[Int[Tensor, " _"]] = []
    for _ in range(_MAX_LEVELS - 1):
        parent, n_coarse, forward = _pair_cells(
            current.n_cells,
            current.lower_addr,
            current.upper_addr,
            weights,
            forward,
        )
        if n_coarse < threshold or n_coarse >= current.n_cells:
            break
        parents.append(parent.detach())
        coarse, weights = _galerkin(current, parent, weights)
        if n_pairs % merge == 0:
            levels.append(coarse)
            maps.append(parent)
        else:
            maps[-1] = parent[maps[-1]]
            levels[-1] = coarse
        n_pairs += 1
        current = coarse
    if len(levels) == 1:
        raise ValueError(
            "GAMG created no coarse level. Reduce nCellsInCoarsestLevel "
            + "or choose another solver."
        )
    return levels, maps, tuple(parents)


def _rebuild_from_cache(
    system: LduSystem,
    parents: tuple[Int[Tensor, " _"], ...],
    merge: int,
) -> tuple[list[LduSystem], list[Int[Tensor, " _"]]]:
    """Rebuild coarse matrices from stored pair-level maps."""
    current = system
    levels = [system]
    maps: list[Int[Tensor, " _"]] = []
    for n_pairs, parent in enumerate(parents):
        if parent.device != current.diag.device:
            parent = parent.to(device=current.diag.device)
        coarse, _weights = _galerkin(current, parent, None)
        if n_pairs % merge == 0:
            levels.append(coarse)
            maps.append(parent)
        else:
            maps[-1] = parent[maps[-1]]
            levels[-1] = coarse
        current = coarse
    return levels, maps


def _initial_weights(
    system: LduSystem, matrix: FvMatrix, agglomerator: AgglomeratorType
) -> Float[Tensor, " F"]:
    match agglomerator:
        case AgglomeratorType.ALGEBRAIC_PAIR:
            return torch.maximum(
                system.upper.detach().abs(), system.lower.detach().abs()
            )
        case AgglomeratorType.FACE_AREA_PAIR:
            return GridFaceOrder.for_grid(matrix.grid).reorder(
                _geometric_weights(matrix, system)
            )


def _geometric_weights(
    matrix: FvMatrix, system: LduSystem
) -> Float[Tensor, " Fs"]:
    """Perturbed single-face areas, still in mesh face order."""
    areas = matrix.grid.internal.Sf_s
    magnitude = torch.linalg.vector_norm(areas, dim=-1)
    tiny = torch.finfo(areas.dtype).tiny
    scale = torch.sqrt(torch.clamp(magnitude, min=tiny))
    factors = torch.tensor(
        (1.0, 1.01, 1.02), dtype=areas.dtype, device=areas.device
    )
    perturbed = areas / scale.unsqueeze(-1) * factors
    weight = torch.linalg.vector_norm(perturbed, dim=-1)
    return weight.detach().to(
        dtype=system.diag.dtype, device=system.diag.device
    )


def _galerkin(
    fine: LduSystem,
    parent: Int[Tensor, " C"],
    weights: Float[Tensor, " F"] | None,
) -> tuple[LduSystem, Float[Tensor, " Fcoarse"]]:
    n_coarse = int(parent.max().item()) + 1
    diag = torch.zeros(n_coarse, dtype=fine.diag.dtype, device=fine.diag.device)
    diag = diag.index_add_(0, parent, fine.diag.detach())
    lower_cell = parent[fine.lower_addr]
    upper_cell = parent[fine.upper_addr]
    inside = lower_cell == upper_cell
    if bool(inside.any()):
        diag = diag.index_add_(
            0,
            lower_cell[inside],
            fine.upper.detach()[inside] + fine.lower.detach()[inside],
        )
    outside = torch.nonzero(~inside, as_tuple=False).reshape(-1)
    if outside.shape[0] == 0:
        empty = torch.empty(0, dtype=torch.int64, device=diag.device)
        zeros = torch.empty(0, dtype=diag.dtype, device=diag.device)
        return (
            LduSystem.from_couplings(diag, empty, empty, zeros, zeros),
            zeros,
        )
    coarse_lower = torch.minimum(lower_cell[outside], upper_cell[outside])
    coarse_upper = torch.maximum(lower_cell[outside], upper_cell[outside])
    swapped = lower_cell[outside] != coarse_lower
    upper = torch.where(
        swapped, fine.lower.detach()[outside], fine.upper.detach()[outside]
    )
    lower = torch.where(
        swapped, fine.upper.detach()[outside], fine.lower.detach()[outside]
    )
    key = coarse_lower * n_coarse + coarse_upper
    unique, inverse = _unique_face_groups(key)
    n_faces = unique.shape[0]
    upper_sum = torch.zeros(n_faces, dtype=diag.dtype, device=diag.device)
    lower_sum = torch.zeros(n_faces, dtype=diag.dtype, device=diag.device)
    upper_sum = upper_sum.index_add_(0, inverse, upper)
    lower_sum = lower_sum.index_add_(0, inverse, lower)
    ordered_lower = unique // n_coarse
    ordered_upper = unique % n_coarse
    order = torch.argsort(ordered_lower, stable=True)
    system = LduSystem.from_couplings(
        diag,
        ordered_lower[order],
        ordered_upper[order],
        upper_sum[order],
        lower_sum[order],
    )
    if weights is None:
        return system, torch.empty(0, dtype=diag.dtype, device=diag.device)
    weight_sum = torch.zeros(
        n_faces, dtype=weights.dtype, device=weights.device
    )
    weight_sum = weight_sum.index_add_(0, inverse, weights[outside])
    return system, weight_sum[order]


def _unique_face_groups(
    key: Int[Tensor, " N"],
) -> tuple[Int[Tensor, " U"], Int[Tensor, " N"]]:
    """Sorted unique keys and the group of every entry.

    Matches ``numpy.unique(..., return_inverse=True)``: keys are sorted,
    and entries that share a key keep their original relative order
    inside the later stable sort.
    """
    order = torch.argsort(key, stable=True)
    sorted_key = key[order]
    n_keys = sorted_key.shape[0]
    first = torch.ones(n_keys, dtype=torch.bool, device=key.device)
    if n_keys > 1:
        first[1:] = sorted_key[1:] != sorted_key[:-1]
    group = torch.cumsum(first.to(dtype=torch.int64), dim=0) - 1
    inverse = torch.empty(n_keys, dtype=torch.int64, device=key.device)
    inverse[order] = group
    return sorted_key[first], inverse


def _pair_cells(
    n_cells: int,
    lower: Int[Tensor, " F"],
    upper: Int[Tensor, " F"],
    weights: Float[Tensor, " F"],
    forward: bool,
) -> tuple[Int[Tensor, " C"], int, bool]:
    """Pair strongly connected fine cells into one coarse cell.

    Matches OpenFOAM ``pairGAMGAgglomeration::agglomerate`` for one level.
    """
    faces, offsets = _cell_faces(n_cells, lower, upper)
    coarse = torch.full((n_cells,), -1, dtype=torch.int64, device=lower.device)
    n_coarse = 0
    order = range(n_cells) if forward else range(n_cells - 1, -1, -1)
    for cell in order:
        if _as_int(coarse[cell]) >= 0:
            continue
        match = _best_ungrouped(
            cell, coarse, lower, upper, weights, faces, offsets
        )
        if match >= 0:
            coarse[upper[match]] = n_coarse
            coarse[lower[match]] = n_coarse
            n_coarse += 1
            continue
        cluster = _best_cluster_face(cell, weights, faces, offsets)
        if cluster >= 0:
            coarse[cell] = max(
                _as_int(coarse[upper[cluster]]),
                _as_int(coarse[lower[cluster]]),
            )
    for cell in order:
        if _as_int(coarse[cell]) < 0:
            coarse[cell] = n_coarse
            n_coarse += 1
    if not forward:
        n_coarse -= 1
        coarse = n_coarse - coarse
        n_coarse += 1
    return coarse, n_coarse, not forward


def _cell_faces(
    n_cells: int, lower: Int[Tensor, " F"], upper: Int[Tensor, " F"]
) -> tuple[Int[Tensor, " 2*F"], Int[Tensor, " {n_cells}+1"]]:
    """Faces incident on each cell: upper role first, then lower role."""
    device = lower.device
    n_faces = lower.shape[0]
    offsets = torch.zeros(n_cells + 1, dtype=torch.int64, device=device)
    if n_faces == 0:
        return torch.empty(0, dtype=torch.int64, device=device), offsets
    face_ids = torch.arange(n_faces, device=device)
    cells = torch.cat((upper, lower))
    incident = torch.cat((face_ids, face_ids))
    faces = incident[torch.argsort(cells, stable=True)]
    offsets[1:] = torch.cumsum(torch.bincount(cells, minlength=n_cells), dim=0)
    return faces, offsets


def _best_ungrouped(
    cell: int,
    coarse: Int[Tensor, " C"],
    lower: Int[Tensor, " F"],
    upper: Int[Tensor, " F"],
    weights: Float[Tensor, " F"],
    faces: Int[Tensor, " 2*F"],
    offsets: Int[Tensor, " C+1"],
) -> int:
    match = -1
    best = float("-inf")
    for slot in range(_as_int(offsets[cell]), _as_int(offsets[cell + 1])):
        face = _as_int(faces[slot])
        ungrouped = (
            _as_int(coarse[upper[face]]) < 0
            and _as_int(coarse[lower[face]]) < 0
        )
        weight = _as_float(weights[face])
        if ungrouped and weight > best:
            match = face
            best = weight
    return match


def _best_cluster_face(
    cell: int,
    weights: Float[Tensor, " F"],
    faces: Int[Tensor, " 2*F"],
    offsets: Int[Tensor, " offsets"],
) -> int:
    match = -1
    best = float("-inf")
    for slot in range(_as_int(offsets[cell]), _as_int(offsets[cell + 1])):
        face = _as_int(faces[slot])
        weight = _as_float(weights[face])
        if weight > best:
            match = face
            best = weight
    return match


# ---------------------------------------------------------------------------
# Scalar helpers
# ---------------------------------------------------------------------------
def _as_int(value: Int[Tensor, ""]) -> int:
    return int(value.item())


def _as_float(value: Float[Tensor, ""]) -> float:
    return float(value.item())
