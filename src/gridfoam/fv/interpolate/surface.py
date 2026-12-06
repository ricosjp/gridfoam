"""Face interpolation for the ``divSchemes`` in ``DivScheme``.

Every face value is ``w psi_O + (1 - w) psi_N + correction``. ``w`` is
the implicit owner weight. ``correction`` is the explicit remainder:
the hanging-face term of ``linear``, the skew and gradient terms of
``cubic``, and the upwind gradient term of ``linearUpwind`` and
``LUST``. Upwind and the limiters have no correction. A zero flux
selects the owner, matching OpenFOAM ``pos0``. A ``V`` suffix computes
``r`` with ``NVDVTVDV``. Non-coupled boundary faces keep the corrected
boundary value.

``LIMITERS`` maps the limited schemes, including the ``V`` forms, to
their TVD functions. A new limiter adds one entry to ``LIMITERS`` and
its enum member to ``DivScheme``. ``is_limited()`` selects the shared
owner weight.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields.boundary import require_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.fv.interpolate.weights import (
    correct_hanging_values,
    linear_face_values,
)
from gridfoam.fv.operators.grad import gauss_gradient, grad
from gridfoam.meta.config.scheme_lines import DivSelection
from gridfoam.meta.enums import DivScheme, GradScheme
from gridfoam.utils.broadcast import broadcast_to
from gridfoam.utils.safe import small_like


def surface_interpolate(
    field: CellField,
    scheme: DivScheme = DivScheme.GAUSS_LINEAR,
    *,
    phi: FaceField | None = None,
    coeff: float = 1.0,
    grad_scheme: GradScheme = GradScheme.GAUSS_LINEAR,
    grad_coeff: float = 1.0,
    grad_base: GradScheme = GradScheme.GAUSS_LINEAR,
) -> FaceField:
    """Interpolate ``field`` with one ``divSchemes`` entry.

    The single-sided values are ``w psi_O + (1 - w) psi_N + correction``.

    Parameters
    ----------
    field : CellField
        Cell values whose boundary has been corrected.
    scheme : DivScheme
        Gauss scheme.  The ``Gauss`` token is part of the enum value.
    phi : FaceField, optional
        Face flux, positive along ``Sf``.  Required by upwind, LUST and
        every limiter.  ``linear`` and ``cubic`` ignore it.
    coeff : float, optional
        ``limitedLinear`` coefficient in ``[0, 1]``.
    grad_scheme : GradScheme, optional
        Gradient used by ``linearUpwind`` and ``LUST``. ``cubic`` always
        uses ``Gauss linear``.
    grad_coeff : float, optional
        Coefficient in ``[0, 1]`` when ``grad_scheme`` is ``cellLimited``.
    grad_base : GradScheme, optional
        Unlimited base gradient when ``grad_scheme`` is ``cellLimited``.
    """
    return interpolate_selected(
        field,
        DivSelection(scheme, coeff, grad_scheme, grad_coeff, grad_base),
        phi,
    )


def interpolate_selected(
    field: CellField, selection: DivSelection, phi: FaceField | None
) -> FaceField:
    """Interpolate ``field`` with a parsed ``divSchemes`` entry.

    Parameters
    ----------
    field : CellField
        Cell values whose boundary has been corrected.
    selection : DivSelection
        Scheme, limiter coefficient and gradient settings.
    phi : FaceField or None
        Face flux, required by upwind, LUST and every limiter.

    Returns
    -------
    FaceField
        Face values, as :func:`surface_interpolate` returns.
    """
    request = _request(field, selection, phi)
    return _with_boundary(field, _face_from_weight(request))


def owner_weight(
    field: CellField,
    flux: Float[Tensor, " Fs"],
    scheme: DivScheme,
    *,
    coeff: float = 1.0,
) -> Float[Tensor, " Fs"]:
    """Owner weight ``w`` of a ``div`` scheme.

    The face value is ``w psi_O + (1 - w) psi_N + correction``.
    ``linear`` and ``cubic`` use the grid weight. ``upwind`` and
    ``linearUpwind`` use ``pos0(flux)``. ``LUST`` blends those two. A
    limiter blends the grid weight with ``pos0(flux)``. The hanging
    term, the cubic terms, and the upwind gradient stay outside ``w``.

    Parameters
    ----------
    field : CellField
        Cell field interpolated by ``scheme``.
    flux : Tensor
        Scalar face flux used by upwind weights and limiters.
    scheme : DivScheme
        Convection scheme that selects the weight.
    coeff : float, optional
        ``limitedLinear`` coefficient in ``[0, 1]``.

    Returns
    -------
    Tensor
        Owner weight on single-sided faces, shape ``(Fs,)``.

    Raises
    ------
    ValueError
        If ``limitedLinear`` has ``coeff`` outside ``[0, 1]``, or a
        ``V`` scheme is applied to a field that is not a vector.
    """
    request = _SurfaceInterpolateRequest(
        field, DivSelection(scheme, coeff), flux
    )
    return _SCHEMES[scheme].owner_weight(request)


def face_correction(
    field: CellField,
    scheme: DivScheme = DivScheme.GAUSS_LINEAR,
    *,
    phi: FaceField | None = None,
    coeff: float = 1.0,
    grad_scheme: GradScheme = GradScheme.GAUSS_LINEAR,
    grad_coeff: float = 1.0,
    grad_base: GradScheme = GradScheme.GAUSS_LINEAR,
) -> Float[Tensor, " Fs *s"] | None:
    """Explicit addition left out of the owner weight.

    ``None`` means the face value is only the weighted owner and
    neighbour values. ``fvm::div`` multiplies this by the face flux.

    Parameters
    ----------
    field : CellField
        Cell values whose boundary has been corrected.
    scheme : DivScheme, optional
        Gauss scheme. The ``Gauss`` token is part of the enum value.
    phi : FaceField, optional
        Face flux, positive along ``Sf``. Required by ``linearUpwind``
        and ``LUST``. ``linear`` and ``cubic`` ignore it.
    coeff : float, optional
        ``limitedLinear`` coefficient in ``[0, 1]``. A limiter stores
        its blend in the owner weight, so this does not change the
        correction.
    grad_scheme : GradScheme, optional
        Gradient used by ``linearUpwind`` and ``LUST``. ``cubic`` always
        uses ``Gauss linear``.
    grad_coeff : float, optional
        Coefficient in ``[0, 1]`` when ``grad_scheme`` is ``cellLimited``.
    grad_base : GradScheme, optional
        Unlimited base gradient when ``grad_scheme`` is ``cellLimited``.
    """
    return correction_selected(
        field,
        DivSelection(scheme, coeff, grad_scheme, grad_coeff, grad_base),
        phi,
    )


def correction_selected(
    field: CellField, selection: DivSelection, phi: FaceField | None
) -> Float[Tensor, " Fs *s"] | None:
    """Explicit face correction of a parsed ``divSchemes`` entry.

    Parameters
    ----------
    field : CellField
        Cell values whose boundary has been corrected.
    selection : DivSelection
        Scheme, limiter coefficient and gradient settings.
    phi : FaceField or None
        Face flux, required by ``linearUpwind`` and ``LUST``.

    Returns
    -------
    Tensor or None
        The correction, as :func:`face_correction` returns.
    """
    selected = _SCHEMES[selection.scheme]
    if selected.correction is None:
        return None
    return selected.correction(_request(field, selection, phi))


@dataclass(frozen=True)
class _SurfaceInterpolateRequest:
    """Arguments shared by the owner weight and the face correction."""

    field: CellField
    selection: DivSelection
    flux: Float[Tensor, " Fs"] | None

    @property
    def scheme(self) -> DivScheme:
        """Selected Gauss scheme."""
        return self.selection.scheme

    def require_flux(self) -> Float[Tensor, " Fs"]:
        """Scalar face flux, required by upwind and limited schemes."""
        if self.flux is None:
            raise ValueError(f"{self.scheme} needs the face flux phi")
        return self.flux

    def gradient(self) -> Float[Tensor, " C *s 3"]:
        """Gradient configured for ``linearUpwind`` and ``LUST``."""
        selection = self.selection
        return _convection_gradient(
            self.field,
            selection.grad_scheme,
            selection.grad_coeff,
            selection.grad_base,
        )


def _request(
    field: CellField, selection: DivSelection, phi: FaceField | None
) -> _SurfaceInterpolateRequest:
    return _SurfaceInterpolateRequest(
        field, selection, _optional_flux(selection.scheme, phi)
    )


type WeightKernel = Callable[[_SurfaceInterpolateRequest], Float[Tensor, " Fs"]]
type CorrectionKernel = Callable[
    [_SurfaceInterpolateRequest], Float[Tensor, " Fs *s"] | None
]


@dataclass(frozen=True)
class _SurfaceScheme:
    """Owner weight and explicit correction of one ``DivScheme``.

    The face value is ``w psi_O + (1 - w) psi_N + correction``.
    ``correction`` is omitted when that addition is zero.
    """

    owner_weight: WeightKernel
    correction: CorrectionKernel | None = None


def _face_from_weight(
    request: _SurfaceInterpolateRequest,
) -> Float[Tensor, " Fs *s"]:
    """``w psi_O + (1 - w) psi_N + correction``."""
    selected = _SCHEMES[request.scheme]
    weight = selected.owner_weight(request)
    owner, neighbour, _ = _owner_neighbour(request.field)
    blended = broadcast_to(weight, owner)
    face = blended * owner + (1.0 - blended) * neighbour
    if selected.correction is None:
        return face
    correction = selected.correction(request)
    if correction is None:
        return face
    return face + correction


def _grid_weight(
    request: _SurfaceInterpolateRequest,
) -> Float[Tensor, " Fs"]:
    """Gauss linear or cubic weight."""
    return request.field.grid.internal.w_s


def _upwind_weight(
    request: _SurfaceInterpolateRequest,
) -> Float[Tensor, " Fs"]:
    """``pos0(flux)`` for upwind and ``linearUpwind``."""
    flux = request.require_flux()
    weight = request.field.grid.internal.w_s
    return (flux >= 0).to(dtype=weight.dtype)


def _lust_weight(
    request: _SurfaceInterpolateRequest,
) -> Float[Tensor, " Fs"]:
    """``0.75`` central and ``0.25`` upwind."""
    return 0.75 * _grid_weight(request) + 0.25 * _upwind_weight(request)


def _limited_weight(
    request: _SurfaceInterpolateRequest,
) -> Float[Tensor, " Fs"]:
    """Limiter blend of the grid weight and ``pos0(flux)``."""
    field = request.field
    flux = request.require_flux()
    central = field.grid.internal.w_s
    ratio = _face_ratio(field, flux, request.scheme.is_vector_form())
    limiter = LIMITERS[request.scheme](ratio, request.selection.coeff)
    return limiter * central + (1.0 - limiter) * _upwind_weight(request)


def _linear_correction(
    request: _SurfaceInterpolateRequest,
) -> Float[Tensor, " Fs *s"] | None:
    """Hanging-face term of ``Gauss linear``, if the grid has any."""
    field = request.field
    grid = field.grid
    internal = grid.internal
    if internal.num_hanging_faces == 0:
        return None
    base = linear_face_values(grid, field.data)
    uncorrected = require_boundary(field).psi.with_single(base)
    gradient = gauss_gradient(grid, uncorrected)
    corrected = correct_hanging_values(grid, base, gradient)
    return corrected - base


def _cubic_correction(
    request: _SurfaceInterpolateRequest,
) -> Float[Tensor, " Fs *s"]:
    """Skew and gradient terms of OpenFOAM ``cubic``.

    The linear combination of the owner and neighbour stays in the
    owner weight.
    """
    field = request.field
    grid = field.grid
    internal = grid.internal
    lam = internal.w_s
    k_sc = lam * (1.0 - lam * (3.0 - 2.0 * lam))
    k_owner = (1.0 - lam).square() * lam
    k_neighbour = lam.square() * (lam - 1.0)
    owner, neighbour, _ = _owner_neighbour(field)
    gradient = grad(field, GradScheme.GAUSS_LINEAR)
    g_owner = gradient[internal.owner_s]
    g_neighbour = gradient[internal.neighbour_s]
    g_face = broadcast_to(k_owner, g_owner) * g_owner
    g_face = g_face + broadcast_to(k_neighbour, g_neighbour) * g_neighbour
    separation = internal.delta_s
    distance = torch.linalg.vector_norm(separation, dim=1)
    delta = 1.0 / distance
    extra = torch.einsum("n...j,nj->n...", g_face, internal.Sf_s)
    extra = extra / broadcast_to(internal.mag_Sf_s * delta, extra)
    skew = broadcast_to(k_sc, owner) * (owner - neighbour)
    return skew + extra


def _linear_upwind_correction(
    request: _SurfaceInterpolateRequest,
) -> Float[Tensor, " Fs *s"]:
    """``(C_f - C_upwind) · grad`` of ``linearUpwind``."""
    return _upwind_correction(
        request.field, request.require_flux(), request.gradient()
    )


def _lust_correction(
    request: _SurfaceInterpolateRequest,
) -> Float[Tensor, " Fs *s"]:
    """Quarter of the ``linearUpwind`` correction."""
    return 0.25 * _linear_upwind_correction(request)


_SCHEMES: Mapping[DivScheme, _SurfaceScheme] = MappingProxyType(
    {
        DivScheme.GAUSS_LINEAR: _SurfaceScheme(
            _grid_weight, _linear_correction
        ),
        DivScheme.GAUSS_CUBIC: _SurfaceScheme(_grid_weight, _cubic_correction),
        DivScheme.GAUSS_UPWIND: _SurfaceScheme(_upwind_weight),
        DivScheme.GAUSS_LINEAR_UPWIND: _SurfaceScheme(
            _upwind_weight, _linear_upwind_correction
        ),
        DivScheme.GAUSS_LUST: _SurfaceScheme(_lust_weight, _lust_correction),
        **{
            scheme: _SurfaceScheme(_limited_weight)
            for scheme in DivScheme
            if scheme.is_limited()
        },
    }
)
"""Owner weight and explicit correction of every ``DivScheme``."""


def _with_boundary(
    field: CellField, single: Float[Tensor, " Fs *s"]
) -> FaceField:
    return require_boundary(field).psi.with_single(single)


def _optional_flux(
    scheme: DivScheme, phi: FaceField | None
) -> Float[Tensor, " Fs"] | None:
    """Scalar face flux when the scheme reads ``phi``.

    ``linear`` and ``cubic`` ignore ``phi``. A scheme that needs it and
    receives none reports that later, from ``require_flux``.
    """
    if not scheme.needs_flux():
        return None
    if phi is None:
        return None
    if phi.component_shape != ():
        raise ValueError("the convection flux phi must be a scalar")
    return phi.single


def _convection_gradient(
    field: CellField,
    scheme: GradScheme,
    coeff: float,
    base: GradScheme,
) -> Float[Tensor, " C *s 3"]:
    if scheme is GradScheme.CELL_LIMITED:
        return grad(field, scheme, coeff=coeff, base=base)
    return grad(field, scheme)


def _owner_neighbour(
    field: CellField,
) -> tuple[
    Float[Tensor, " Fs *s"],
    Float[Tensor, " Fs *s"],
    Float[Tensor, " Fs"],
]:
    internal = field.grid.internal
    return (
        field.data[internal.owner_s],
        field.data[internal.neighbour_s],
        internal.w_s,
    )


def _upwind_correction(
    field: CellField,
    flux: Float[Tensor, " Fs"],
    gradient: Float[Tensor, " C *s 3"],
) -> Float[Tensor, " Fs *s"]:
    """``(C_f - C_upwind) · grad`` of ``linearUpwind``.

    The upwind cell is the owner where ``flux >= 0``, the same choice
    as ``pos0``.
    """
    grid = field.grid
    internal = grid.internal
    positive = flux >= 0
    cells = torch.where(positive, internal.owner_s, internal.neighbour_s)
    # A neighbour across a periodic seam is seen through its image.
    image = torch.where(
        positive[:, None],
        grid.cell_centers[cells],
        grid.cell_centers[cells] + internal.neighbour_shift_s,
    )
    delta = grid.face_centers[internal.single_idx] - image
    return torch.einsum("n...j,nj->n...", gradient[cells], delta)


def _limited_linear(
    ratio: Float[Tensor, " Fs"], coeff: float
) -> Float[Tensor, " Fs"]:
    if not 0.0 <= coeff <= 1.0:
        raise ValueError("limitedLinear coefficient must be in [0, 1]")
    return (2.0 / max(coeff, small_like(ratio)) * ratio).clamp(0.0, 1.0)


def _van_leer(
    ratio: Float[Tensor, " Fs"], coeff: float
) -> Float[Tensor, " Fs"]:
    magnitude = ratio.abs()
    return (ratio + magnitude) / (1.0 + magnitude)


def _minmod(ratio: Float[Tensor, " Fs"], coeff: float) -> Float[Tensor, " Fs"]:
    return ratio.clamp(0.0, 1.0)


def _superbee(
    ratio: Float[Tensor, " Fs"], coeff: float
) -> Float[Tensor, " Fs"]:
    one = torch.ones_like(ratio)
    return torch.maximum(
        torch.maximum(
            torch.minimum(2.0 * ratio, one),
            torch.minimum(ratio, 2.0 * one),
        ),
        torch.zeros_like(ratio),
    )


def _koren(ratio: Float[Tensor, " Fs"], coeff: float) -> Float[Tensor, " Fs"]:
    two = torch.full_like(ratio, 2.0)
    third = (1.0 + 2.0 * ratio) / 3.0
    capped = torch.minimum(torch.minimum(2.0 * ratio, third), two)
    return torch.maximum(torch.zeros_like(ratio), capped)


type Limiter = Callable[[Float[Tensor, " Fs"], float], Float[Tensor, " Fs"]]
"""``(r, coeff) -> limiter`` of one TVD / NVD scheme."""

LIMITERS: Mapping[DivScheme, Limiter] = MappingProxyType(
    {
        DivScheme.GAUSS_LIMITED_LINEAR: _limited_linear,
        DivScheme.GAUSS_LIMITED_LINEAR_V: _limited_linear,
        DivScheme.GAUSS_VAN_LEER: _van_leer,
        DivScheme.GAUSS_VAN_LEER_V: _van_leer,
        DivScheme.GAUSS_MINMOD: _minmod,
        DivScheme.GAUSS_MINMOD_V: _minmod,
        DivScheme.GAUSS_SUPERBEE: _superbee,
        DivScheme.GAUSS_SUPERBEE_V: _superbee,
        DivScheme.GAUSS_KOREN: _koren,
        DivScheme.GAUSS_KOREN_V: _koren,
    }
)
"""Limiter function of every ``DivScheme`` with ``is_limited()``."""


def _face_ratio(
    field: CellField, flux: Float[Tensor, " Fs"], is_vector_form: bool
) -> Float[Tensor, " Fs"]:
    """NVDTVD ``r``, or NVDVTVDV ``r`` for a ``V`` scheme."""
    grid = field.grid
    internal = grid.internal
    separation = internal.delta_s
    if is_vector_form:
        if field.component_shape != (3,):
            raise ValueError("a V scheme needs a vector field")
        phi = field.data
        gradient = grad(field, GradScheme.GAUSS_LINEAR)
        return _vector_r(
            flux,
            phi[internal.owner_s],
            phi[internal.neighbour_s],
            gradient[internal.owner_s],
            gradient[internal.neighbour_s],
            separation,
        )
    phi, gradient = _scalar_argument(field)
    return _scalar_r(
        flux,
        phi[internal.owner_s],
        phi[internal.neighbour_s],
        gradient[internal.owner_s],
        gradient[internal.neighbour_s],
        separation,
    )


def _scalar_argument(
    field: CellField,
) -> tuple[Float[Tensor, " C"], Float[Tensor, " C 3"]]:
    """Field passed to NVDTVD.  Vectors use ``magSqr``."""
    if field.component_shape == ():
        return field.data, grad(field, GradScheme.GAUSS_LINEAR)
    data = field.data.reshape(field.data.shape[0], -1).square().sum(dim=1)
    boundary = require_boundary(field)
    psi = boundary.psi

    def squared(values: Float[Tensor, " F *s"]) -> Float[Tensor, " F"]:
        if values.ndim == 1:
            return values.square()
        if values.shape[0] == 0:
            return values.new_zeros(0)
        flat = values.reshape(values.shape[0], -1)
        return flat.square().sum(dim=1)

    face = FaceField.from_faces(
        field.grid,
        dimension=field.dimension,
        domain=squared(psi.domain),
        immersed_owner=squared(psi.immersed_owner),
        immersed_neighbour=squared(psi.immersed_neighbour),
    )
    boundary_correction = replace(boundary, psi=face)
    assert field.boundary is not None
    scalar = replace(
        field,
        data=data,
        boundary=replace(field.boundary, values=boundary_correction),
        old_time=None,
    )
    return data, grad(scalar, GradScheme.GAUSS_LINEAR)


def _scalar_r(
    flux: Float[Tensor, " Fs"],
    phi_owner: Float[Tensor, " Fs"],
    phi_neighbour: Float[Tensor, " Fs"],
    grad_owner: Float[Tensor, " Fs 3"],
    grad_neighbour: Float[Tensor, " Fs 3"],
    separation: Float[Tensor, " Fs 3"],
) -> Float[Tensor, " Fs"]:
    """Scalar TVD gradient ratio that drives NVD / TVD limiters.

    Matches OpenFOAM ``NVDTVD::r``.
    """
    grad_f = phi_neighbour - phi_owner
    upwind = torch.where((flux > 0)[:, None], grad_owner, grad_neighbour)
    grad_c = torch.einsum("nj,nj->n", separation, upwind)
    return _ratio(grad_c, grad_f)


def _vector_r(
    flux: Float[Tensor, " Fs"],
    phi_owner: Float[Tensor, " Fs 3"],
    phi_neighbour: Float[Tensor, " Fs 3"],
    grad_owner: Float[Tensor, " Fs 3 3"],
    grad_neighbour: Float[Tensor, " Fs 3 3"],
    separation: Float[Tensor, " Fs 3"],
) -> Float[Tensor, " Fs"]:
    """Vector TVD gradient ratio for vector convection limiters.

    Matches OpenFOAM ``NVDVTVDV::r``.
    """
    grad_f = phi_neighbour - phi_owner
    upwind = torch.where(
        (flux > 0).reshape(-1, 1, 1), grad_owner, grad_neighbour
    )
    # Gradient axes are [physical component, derivative direction].
    # Project the Taylor increment J d onto the observed vector jump.
    grad_c = torch.einsum("ni,nij,nj->n", grad_f, upwind, separation)
    return _ratio(grad_c, grad_f.square().sum(dim=-1))


def _ratio(
    grad_c: Float[Tensor, " Fs"], grad_f: Float[Tensor, " Fs"]
) -> Float[Tensor, " Fs"]:
    """``2 grad_c/grad_f - 1``, with the OpenFOAM 1000-to-1 ceiling.

    The gradient ratio is limited to avoid overflow when ``grad_f`` is
    too small.

    References
    ----------
    https://cpp.openfoam.org/v10/NVDVTVDV_8H_source.html
    """
    big = grad_c.abs() >= 1000.0 * grad_f.abs()
    sign = torch.sign(grad_c) * torch.sign(grad_f)
    safe = torch.where(grad_f != 0, grad_f, torch.ones_like(grad_f))
    divided = 2.0 * (grad_c / safe) - 1.0
    return torch.where(big, 2000.0 * sign - 1.0, divided)
