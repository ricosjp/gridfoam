"""Cell-centred gradients for the ``gradSchemes`` in ``GradScheme``.

Concrete gradient objects implement ``IGradOperator``; ``cellLimited``
composes a limiter with another gradient implementation.
"""

from __future__ import annotations

from typing import override

import torch
from jaxtyping import Float, Int
from torch import Tensor

from gridfoam.core.fields.boundary import require_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.interfaces import IGradOperator
from gridfoam.fv.interpolate.weights import (
    correct_hanging_values,
    linear_face_values,
)
from gridfoam.meta.enums import GradScheme
from gridfoam.utils.broadcast import broadcast_to
from gridfoam.utils.safe import small_like


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def gauss_gradient(grid: IGrid, psi_f: FaceField) -> Float[Tensor, " C *s 3"]:
    """Green-Gauss gradient ``sum_f psi_f Sf / V`` from face values.

    ``psi_f`` is a complete face field.  The hanging-face correction builds
    it with ``interpolate``, whose boundary sides come from the cell
    field.  This operator does not read that cache again.

    Parameters
    ----------
    grid : IGrid
        Grid that owns ``psi_f`` and supplies areas and volumes.
    psi_f : FaceField
        Complete face field, including boundary sides.

    Returns
    -------
    Tensor
        Cell gradient ``sum_f psi_f Sf / V``, shape ``(C, *s, 3)``.
    """
    internal = grid.internal
    grad = torch.zeros(
        (grid.num_cells, *psi_f.component_shape, 3),
        dtype=psi_f.single.dtype,
        device=psi_f.single.device,
    )
    flux = torch.einsum("n...,nj->n...j", psi_f.single, internal.Sf_s)
    grad = grad.index_add(0, internal.owner_s, flux)
    grad = grad.index_add(0, internal.neighbour_s, -flux)
    for kind, side in grid.boundary_keys:
        grad = grad.index_add(
            0,
            grid.boundary_cells(kind, side),
            torch.einsum(
                "n...,nj->n...j",
                psi_f.boundary_side(kind, side),
                grid.boundary_Sf(kind, side),
            ),
        )
    return grad / broadcast_to(grid.cell_volumes, grad)


def grad(
    field: CellField,
    scheme: GradScheme = GradScheme.GAUSS_LINEAR,
    *,
    coeff: float = 1.0,
    base: GradScheme = GradScheme.GAUSS_LINEAR,
) -> Float[Tensor, " C *s 3"]:
    """Cell-centred gradient for the configured ``gradSchemes`` entry.

    ``Gauss linear`` interpolates with ``interpolate`` and integrates
    ``psi_f Sf``.  ``leastSquares`` is ``least_squares_gradient``.
    ``cellLimited`` multiplies that gradient by the minmod cell limiter.
    Each physical component has one limiter for all derivative directions.
    A coefficient below ``small_like`` of
    the field returns the unlimited gradient.  ``k < 1`` expands the
    neighbour bounds by ``(1/k - 1)`` times their range.

    Parameters
    ----------
    field : CellField
        Cell values whose boundary has been corrected.
    scheme : GradScheme
        ``Gauss linear``, ``leastSquares`` or ``cellLimited``.
    coeff : float, optional
        ``cellLimited`` coefficient in ``[0, 1]``.
    base : GradScheme, optional
        Scheme inside ``cellLimited``: ``Gauss linear`` or ``leastSquares``.

    Returns
    -------
    Tensor
        Values with physical units ``[field] / length``. The raw tensor
        does not carry dimension metadata.
    """
    return make_gradient(scheme, coeff=coeff, base=base).evaluate(field)


class GaussGradient(IGradOperator):
    """Cell gradients from linearly interpolated faces and the Gauss theorem."""

    @override
    def evaluate(self, field: CellField) -> Tensor:
        return gauss_gradient(field.grid, _gauss_linear_faces(field))


class LeastSquaresGradient(IGradOperator):
    """Cell gradients from area-weighted least-squares face increments."""

    @override
    def evaluate(self, field: CellField) -> Tensor:
        return _least_squares_gradient(field)


class CellLimitedGradient(IGradOperator):
    """Component-wise cell limiter applied to a base gradient.

    One limiter per cell and physical component scales every derivative
    direction. For velocity, the gradient axes are
    ``(cell, velocity_component, derivative_direction)``.

    Parameters
    ----------
    base : IGradOperator
        Unlimited gradient used for face extrapolation.
    coeff : float
        Limiting strength in ``[0, 1]``. Zero disables limiting; one
        restricts extrapolated values to neighbouring field extrema.
    """

    def __init__(self, base: IGradOperator, coeff: float) -> None:
        if not 0.0 <= coeff <= 1.0:
            raise ValueError("cellLimited coefficient must be in [0, 1]")
        self.base = base
        self.coeff = coeff

    @override
    def evaluate(self, field: CellField) -> Tensor:
        raw_grad = self.base.evaluate(field)
        if self.coeff < small_like(raw_grad).item():
            return raw_grad
        limiter = _cell_limiter(field, raw_grad, self.coeff)
        return raw_grad * limiter[..., None]


def make_gradient(
    scheme: GradScheme,
    *,
    coeff: float = 1.0,
    base: GradScheme = GradScheme.GAUSS_LINEAR,
) -> IGradOperator:
    """Create a gradient kernel from the selected scheme and limiter.

    Parameters
    ----------
    scheme : GradScheme
        Gauss linear, least-squares or cell-limited gradient.
    coeff : float, optional
        Limiting strength in ``[0, 1]``, used only for ``cellLimited``.
    base : GradScheme, optional
        Unlimited gradient wrapped by ``cellLimited``.

    Returns
    -------
    IGradOperator
        Kernel whose output has axes ``(cell, *components, direction)``.

    Raises
    ------
    ValueError
        If the scheme is unsupported, the limiter coefficient is invalid,
        or ``cellLimited`` is used as its own base.
    """
    match scheme:
        case GradScheme.GAUSS_LINEAR:
            return GaussGradient()
        case GradScheme.LEAST_SQUARES:
            return LeastSquaresGradient()
        case GradScheme.CELL_LIMITED:
            if base is GradScheme.CELL_LIMITED:
                raise ValueError(
                    "cellLimited wraps Gauss linear or leastSquares"
                )
            return CellLimitedGradient(make_gradient(base), coeff)
    raise ValueError(f"unknown gradient scheme: {scheme}")


# ---------------------------------------------------------------------------
# Gauss linear faces
# ---------------------------------------------------------------------------
def _gauss_linear_faces(field: CellField) -> FaceField:
    """Linear faces with the hanging correction used by ``Gauss linear``."""
    grid = field.grid
    single = linear_face_values(grid, field.data)
    face = require_boundary(field).psi.with_single(single)
    if grid.internal.num_hanging_faces:
        provisional = gauss_gradient(grid, face)
        face = face.with_single(
            correct_hanging_values(grid, single, provisional)
        )
    return face


# ---------------------------------------------------------------------------
# Least-squares gradient
# ---------------------------------------------------------------------------
def _least_squares_gradient(
    field: CellField, *, hanging_cells_only: bool = False
) -> Float[Tensor, " C *s 3"]:
    """Least-squares cell gradient from face increments.

    An internal face of area ``|Sf|`` and owner weight ``w`` adds
    ``(1 - w) |Sf| / |d|^2`` to the owner and ``w |Sf| / |d|^2`` to the
    neighbour.  An uncoupled boundary face uses ``|Sf| / |d|^2``.
    ``d`` points from owner to neighbour, or from the cell to the
    boundary face.  With ``hanging_cells_only`` the result is valid
    only on cells adjacent to hanging faces
    (OpenFOAM ``leastSquares``).

    Parameters
    ----------
    field : CellField
        Cell values whose boundary has been corrected.
    hanging_cells_only : bool
        Assemble the right-hand side only on faces that touch a hanging
        cell.  Read the gradient only on those cells.
    """
    grid = field.grid
    if grid.cache.lsq_face_idx is None:
        lsq_face_idx = torch.nonzero(
            grid.internal.hang_cell_mask[grid.internal.owner_s]
            | grid.internal.hang_cell_mask[grid.internal.neighbour_s],
            as_tuple=True,
        )[0]
        grid.cache.cache_lsq_face_idx(lsq_face_idx)
    if grid.cache.lsq_ata_inv is None:
        grid.cache.cache_lsq_ata_inv(_lsq_ata_inv(grid))

    psi_f = require_boundary(field).psi
    grid, internal = field.grid, field.grid.internal
    psi = field.data
    atb = torch.zeros(
        (grid.num_cells, *field.component_shape, 3),
        dtype=psi.dtype,
        device=psi.device,
    )
    if hanging_cells_only:
        owner = internal.owner_s[grid.cache.lsq_face_idx]
        neighbour = internal.neighbour_s[grid.cache.lsq_face_idx]
        d = internal.delta_s[grid.cache.lsq_face_idx]
    else:
        owner, neighbour = internal.owner_s, internal.neighbour_s
        d = internal.delta_s
    dpsi = psi[neighbour] - psi[owner]
    weight = internal.w_s
    area = internal.mag_Sf_s
    if hanging_cells_only:
        weight = weight[grid.cache.lsq_face_idx]
        area = area[grid.cache.lsq_face_idx]
    atb = _lsq_rhs(atb, owner, d, dpsi, (1.0 - weight) * area)
    atb = _lsq_rhs(atb, neighbour, d, dpsi, weight * area)

    for kind, side in grid.boundary_keys:
        cells = grid.boundary_cells(kind, side)
        area = grid.boundary_Sf(kind, side)
        atb = _lsq_boundary(
            atb,
            cells,
            grid.boundary_delta(kind, side),
            psi_f.boundary_side(kind, side) - psi[cells],
            torch.linalg.vector_norm(area, dim=1),
            internal.hang_cell_mask,
            hanging_cells_only,
        )
    return torch.einsum("nij,n...j->n...i", grid.cache.lsq_ata_inv, atb)


def _lsq_scale(
    d: Float[Tensor, " K 3"], weight: Float[Tensor, " K"]
) -> Float[Tensor, " K"]:
    """``weight / |d|^2`` for one least-squares face."""
    d2 = torch.sum(d * d, dim=1)
    return weight / torch.where(d2 > 0, d2, torch.ones_like(d2))


def _lsq_rhs(
    atb: Float[Tensor, " C *s 3"],
    cells: Int[Tensor, " K"],
    d: Float[Tensor, " K 3"],
    dpsi: Float[Tensor, " K *s"],
    weight: Float[Tensor, " K"],
) -> Float[Tensor, " C *s 3"]:
    scale = _lsq_scale(d, weight)
    contrib = torch.einsum("n...,nj->n...j", dpsi, scale[:, None] * d)
    return atb.index_add(0, cells, contrib)


def _lsq_boundary(
    atb: Float[Tensor, " C *s 3"],
    cells: Int[Tensor, " Fb"],
    distance: Float[Tensor, " Fb 3"],
    dpsi: Float[Tensor, " Fb *s"],
    weight: Float[Tensor, " Fb"],
    hang: Tensor,
    hanging_cells_only: bool,
) -> Float[Tensor, " C *s 3"]:
    if hanging_cells_only:
        select = hang[cells]
        if not bool(torch.any(select)):
            return atb
        cells = cells[select]
        distance = distance[select]
        dpsi = dpsi[select]
        weight = weight[select]
    return _lsq_rhs(atb, cells, distance, dpsi, weight)


def _lsq_outer(
    d: Float[Tensor, " Fs 3"], weight: Float[Tensor, " Fs"]
) -> Float[Tensor, " Fs 3 3"]:
    """``weight/|d|^2 * d d^T`` for one least-squares face contribution."""
    d2 = torch.sum(d * d, dim=1)
    scale = weight / torch.where(d2 > 0, d2, torch.ones_like(d2))
    return scale[:, None, None] * d[:, :, None] * d[:, None, :]


def _boundary_lsq_vectors(
    grid: IGrid,
) -> list[
    tuple[Int[Tensor, " Fb"], Float[Tensor, " Fb 3"], Float[Tensor, " Fb"]]
]:
    """``(cells, d, |Sf|)`` for every boundary side."""
    return [
        (
            grid.boundary_cells(kind, side),
            grid.boundary_delta(kind, side),
            torch.linalg.vector_norm(grid.boundary_Sf(kind, side), dim=1),
        )
        for kind, side in grid.boundary_keys
    ]


def _lsq_ata_inv(grid: IGrid) -> Float[Tensor, " C 3 3"]:
    centers = grid.cell_centers
    owner_s = grid.internal.owner_s
    neighbour_s = grid.internal.neighbour_s
    weight_s = grid.internal.w_s
    mag_sf_s = grid.internal.mag_Sf_s
    ata = torch.zeros(
        (centers.shape[0], 3, 3), dtype=centers.dtype, device=centers.device
    )
    separation = grid.internal.delta_s
    ata = ata.index_add_(
        0, owner_s, _lsq_outer(separation, (1.0 - weight_s) * mag_sf_s)
    )
    ata = ata.index_add_(
        0, neighbour_s, _lsq_outer(separation, weight_s * mag_sf_s)
    )
    for cells, distance, magnitude in _boundary_lsq_vectors(grid):
        ata = ata.index_add_(0, cells, _lsq_outer(distance, magnitude))
    # Batched CUDA pinv on O(10^5) matrices allocates a huge workspace; chunk.
    return _batched_pinv(ata)


def _batched_pinv(
    ata: Float[Tensor, " C 3 3"], *, chunk_size: int = 8192
) -> Float[Tensor, " C 3 3"]:
    """Pseudoinverse of ``(N, 3, 3)`` Hermitian blocks in chunks."""
    n = ata.shape[0]
    if n <= chunk_size:
        return torch.linalg.pinv(ata, hermitian=True)
    parts = [
        torch.linalg.pinv(ata[i : i + chunk_size], hermitian=True)
        for i in range(0, n, chunk_size)
    ]
    return torch.cat(parts, dim=0)


# ---------------------------------------------------------------------------
# Cell limiter
# ---------------------------------------------------------------------------
def _cell_limiter(
    field: CellField, raw_grad: Float[Tensor, " C *s 3"], coeff: float
) -> Float[Tensor, " C *s"]:
    """Minmod scale that keeps ``(Cf - C) & grad`` inside neighbour bounds.

    The bounds are the min and max of the cell and every adjacent value.
    ``coeff < 1`` widens them by ``(1/coeff - 1)`` times that range.
    Each face then keeps the smallest scale that stays inside.
    """
    psi = field.data
    # get the maximum and minimum of the neighbour values
    maximum, minimum = _neighbour_bounds(field)
    # widen the deltas by the coefficient
    max_delta, min_delta = _widen_deltas(maximum - psi, minimum - psi, coeff)
    # limit the extrapolations
    return _limit_extrapolations(field, raw_grad, max_delta, min_delta)


def _neighbour_bounds(
    field: CellField,
) -> tuple[Float[Tensor, " C *s"], Float[Tensor, " C *s"]]:
    """Min and max of each cell and the values across its faces."""
    psi = field.data
    maximum, minimum = psi.clone(), psi.clone()
    grid = field.grid
    internal = grid.internal
    maximum, minimum = _include_neighbours(
        maximum, minimum, internal.owner_s, psi[internal.neighbour_s]
    )
    maximum, minimum = _include_neighbours(
        maximum, minimum, internal.neighbour_s, psi[internal.owner_s]
    )
    boundary = require_boundary(field).psi
    for kind, side in grid.boundary_keys:
        maximum, minimum = _include_neighbours(
            maximum,
            minimum,
            grid.boundary_cells(kind, side),
            boundary.boundary_side(kind, side),
        )
    return maximum, minimum


def _include_neighbours(
    maximum: Float[Tensor, " C *s"],
    minimum: Float[Tensor, " C *s"],
    cells: Int[Tensor, " F"],
    values: Float[Tensor, " F *s"],
) -> tuple[Float[Tensor, " C *s"], Float[Tensor, " C *s"]]:
    """Fold ``values`` into the neighbour max and min of ``cells``."""
    return (
        _scatter(maximum, cells, values, "amax"),
        _scatter(minimum, cells, values, "amin"),
    )


def _widen_deltas(
    max_delta: Float[Tensor, " C *s"],
    min_delta: Float[Tensor, " C *s"],
    coeff: float,
) -> tuple[Float[Tensor, " C *s"], Float[Tensor, " C *s"]]:
    """Expand the allowed rise and fall when ``coeff`` is below one."""
    if coeff >= 1.0:
        return max_delta, min_delta
    pad = (1.0 / coeff - 1.0) * (max_delta - min_delta)
    return max_delta + pad, min_delta - pad


def _limit_extrapolations(
    field: CellField,
    raw_grad: Float[Tensor, " C *s 3"],
    max_delta: Float[Tensor, " C *s"],
    min_delta: Float[Tensor, " C *s"],
) -> Float[Tensor, " C *s"]:
    """Minimum face scale that keeps every extrapolation in bounds."""
    grid = field.grid
    internal = grid.internal
    centers = grid.cell_centers
    faces = grid.face_centers[internal.single_idx]
    limiter = torch.ones_like(field.data)
    limiter = _limit_faces(
        limiter,
        internal.owner_s,
        faces - centers[internal.owner_s],
        raw_grad,
        max_delta,
        min_delta,
    )
    limiter = _limit_faces(
        limiter,
        internal.neighbour_s,
        faces - centers[internal.neighbour_s] - internal.neighbour_shift_s,
        raw_grad,
        max_delta,
        min_delta,
    )
    for kind, side in grid.boundary_keys:
        limiter = _limit_faces(
            limiter,
            grid.boundary_cells(kind, side),
            grid.boundary_delta(kind, side),
            raw_grad,
            max_delta,
            min_delta,
        )
    return limiter


def _limit_faces(
    limiter: Float[Tensor, " C *s"],
    cells: Int[Tensor, " F"],
    delta: Float[Tensor, " F 3"],
    raw_grad: Float[Tensor, " C *s 3"],
    max_delta: Float[Tensor, " C *s"],
    min_delta: Float[Tensor, " C *s"],
) -> Float[Tensor, " C *s"]:
    """Tighten ``limiter`` where this face's extrapolation leaves the bounds."""
    if cells.numel() == 0:
        return limiter
    extrap = _extrapolate_to_faces(raw_grad[cells], delta)
    ratio = _bound_ratio(extrap, max_delta[cells], min_delta[cells])
    return _scatter(limiter, cells, ratio, "amin")


def _bound_ratio(
    extrap: Float[Tensor, " F *s"],
    max_delta: Float[Tensor, " F *s"],
    min_delta: Float[Tensor, " F *s"],
) -> Float[Tensor, " F *s"]:
    """Scale that pulls an overshooting extrapolation back to the bound.

    A rise uses ``max_delta`` and a fall uses ``min_delta``. An
    extrapolation already inside the bounds keeps scale ``1``.
    """
    small = small_like(extrap)
    safe = torch.where(extrap != 0, extrap, torch.ones_like(extrap))
    ratio = torch.ones_like(extrap)
    ratio = torch.where(extrap > small, max_delta / safe, ratio)
    ratio = torch.where(extrap < -small, min_delta / safe, ratio)
    return ratio.clamp(0.0, 1.0)


def _extrapolate_to_faces(
    gradient: Float[Tensor, " N *s 3"], delta: Float[Tensor, " N 3"]
) -> Float[Tensor, " N *s"]:
    """Taylor increment ``sum_j d(psi_i)/dx_j (Cf - C)_j``.

    Gridfoam stores physical components before derivative directions,
    transposed relative to OpenFOAM's vector gradient tensor. Contract
    the final axis for scalars, vectors and higher-rank fields alike.

    Parameters
    ----------
    gradient : Tensor
        Cell gradient on the faces' cells, ``[N *s 3]``.
    delta : Tensor
        ``Cf - C`` on those faces, ``[N 3]``.
    """
    return torch.einsum("n...j,nj->n...", gradient, delta)


def _scatter(
    base: Float[Tensor, " C *s"],
    index: Int[Tensor, " F"],
    values: Float[Tensor, " F *s"],
    reduce: str,
) -> Float[Tensor, " C *s"]:
    """``scatter_reduce`` along cells, keeping the current value."""
    if index.numel() == 0:
        return base
    view = (index.shape[0],) + (1,) * (values.ndim - 1)
    idx = index.reshape(view).expand_as(values)
    return base.scatter_reduce(0, idx, values, reduce=reduce, include_self=True)
