"""Implicit time derivative and the ``ddtCorr`` flux correction.

``ddt`` is OpenFOAM ``fvm::ddt`` on a stationary grid: a cell-local
diagonal, with no face interpolation.  ``ddt_corr`` is ``fvc::ddtCorr``.
Both read ``old_time`` stored on the field.  The face velocity comes from
``interpolate``.  The moving-mesh ``V0`` branch of Crank-Nicolson is
not applied.

The scheme branches below keep the time weights beside the assembled
diagonal, source and flux correction.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from types import MappingProxyType
from typing import assert_never, final, override

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields.boundary import calculated_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.fv.interfaces import IDdtOperator
from gridfoam.fv.interpolate.interpolate import interpolate
from gridfoam.fv.interpolate.weights import linear_face_values
from gridfoam.fv.matrix import FvMatrix
from gridfoam.meta.enums import DdtScheme
from gridfoam.utils.broadcast import broadcast_to
from gridfoam.utils.dimensions import (
    assert_compatible,
    dimArea,
    dimless,
    dimTime,
)
from gridfoam.utils.safe import small_like


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def old_time_levels(scheme: DdtScheme) -> int:
    """How many ``old_time`` levels one scheme reads.

    ``steadyState`` reads none. ``Euler`` and ``localEuler`` read the
    previous step. ``backward`` and ``CrankNicolson`` also read the step
    before that. ``CrankNicolson`` keeps its time derivative on
    ``CrankNicolsonMemory``, one value advanced each time step.

    Parameters
    ----------
    scheme : DdtScheme
        ``ddtSchemes`` entry.

    Returns
    -------
    int
        Depth passed to ``CellField.store_old_time``.
    """
    return OLD_TIME_LEVELS[scheme]


OLD_TIME_LEVELS: Mapping[DdtScheme, int] = MappingProxyType(
    {
        DdtScheme.STEADY_STATE: 0,
        DdtScheme.EULER: 1,
        DdtScheme.LOCAL_EULER: 1,
        DdtScheme.BACKWARD: 2,
        DdtScheme.CRANK_NICOLSON: 2,
    }
)
"""``old_time`` depth read by each ``ddtSchemes`` entry."""


@dataclass(frozen=True, eq=False)
class CrankNicolsonMemory:
    """Stored ``ddt0`` history of one Crank-Nicolson unknown.

    OpenFOAM keeps it on the object registry and updates it once per time
    index. Here the history is a value: after ``store_old_time``,
    :meth:`advance` returns the history of the new step, and every
    ``ddt`` call of that step only reads it. The first step
    (``steps == 1``) is Euler. The next step blends with the first-order
    derivative. Later steps use the off-centred derivative from the
    previous step.

    Attributes
    ----------
    ddt0 : Tensor or None
        Previous time derivative of the volume field, ``[C, *s]``.
    steps : int
        Number of time steps the history was advanced.
    old : CellField or None
        ``old_time`` snapshot the history was advanced for.
    """

    ddt0: Float[Tensor, " C *s"] | None = None
    steps: int = 0
    old: CellField | None = dataclass_field(default=None, repr=False)

    def advance(self, field: CellField, oc_coeff: float) -> CrankNicolsonMemory:
        """History of the step whose old level ``field`` has just stored.

        Parameters
        ----------
        field : CellField
            Unknown after ``store_old_time``.
        oc_coeff : float
            Off-centering coefficient in ``[0, 1]``.

        Returns
        -------
        CrankNicolsonMemory
            This history with ``ddt0`` and ``steps`` of the new step.

        Raises
        ------
        ValueError
            ``field`` has no old level, the history was already advanced
            for ``field.old_time``, or ``oc_coeff`` is out of range.
        """
        _off_centre_scale(oc_coeff)
        old = field.old_time
        if old is None:
            raise ValueError("CrankNicolson history needs store_old_time")
        if self.old is old:
            raise ValueError(
                "CrankNicolson history was already advanced for this "
                "old level; store_old_time first"
            )
        older = None if old.old_time is None else old.old_time.data
        derivative = _cn_old_derivative(
            old.data, older, field.delta_t0, self.ddt0, self.steps, oc_coeff
        )
        return replace(self, ddt0=derivative, steps=self.steps + 1, old=old)


@dataclass(frozen=True, eq=False)
class DdtCorrMemory:
    """Stored history of the Crank-Nicolson ``ddtCorr`` of ``U`` and ``phi``.

    The flux counterpart of :class:`CrankNicolsonMemory`, kept apart
    because only the velocity has it and ``fvc::ddtCorr`` advances it
    from both ``U`` and ``phi``. After ``store_old_time`` on both,
    :meth:`advance` returns the history of the new step, and every
    ``ddt_corr`` call of that step only reads it.

    Attributes
    ----------
    ddt0 : Tensor or None
        Previous derivative of the cell velocity, ``[C, 3]``.
    dphi0 : FaceField or None
        Previous derivative of the face flux, including the boundary.
    ub : FaceField or None
        Previous derivative of the boundary velocity.
    steps : int
        Number of time steps the history was advanced.
    old : tuple of CellField and FaceField, or None
        ``old_time`` snapshots of velocity and flux the history was
        advanced for.
    """

    ddt0: Float[Tensor, " C 3"] | None = None
    dphi0: FaceField | None = None
    ub: FaceField | None = None
    steps: int = 0
    old: tuple[CellField, FaceField] | None = dataclass_field(
        default=None, repr=False
    )

    def advance(
        self, velocity: CellField, phi: FaceField, oc_coeff: float
    ) -> DdtCorrMemory:
        """History of the step just stored on ``U`` and ``phi``.

        Parameters
        ----------
        velocity : CellField
            Velocity after ``store_old_time``, with a corrected boundary.
        phi : FaceField
            Flux after ``store_old_time``.
        oc_coeff : float
            Off-centering coefficient in ``[0, 1]``.

        Returns
        -------
        DdtCorrMemory
            This history with the derivatives of the new step.

        Raises
        ------
        ValueError
            The old levels are missing or out of step, or the history was
            already advanced for them.
        """
        _off_centre_scale(oc_coeff)
        velocity0, phi0 = velocity.old_time, phi.old_time
        if velocity0 is None or phi0 is None:
            raise ValueError("ddtCorr requires store_old_time on U and phi")
        if self.old is not None and (
            self.old[0] is velocity0 or self.old[1] is phi0
        ):
            raise ValueError(
                "ddtCorr history was already advanced for these old "
                "levels; store_old_time first"
            )
        dt0, phi_dt0 = velocity.delta_t0, phi.delta_t0
        older = velocity0.old_time
        older_phi = phi0.old_time
        older_u = None if older is None else older.data
        older_flux = None if older_phi is None else older_phi.single
        out_of_step = (older_u is None) != (older_flux is None)
        if out_of_step or (older_u is not None and dt0 != phi_dt0):
            raise ValueError(
                "CrankNicolson ddtCorr needs synchronised U/phi history"
            )
        steps = self.steps
        return DdtCorrMemory(
            ddt0=_cn_old_derivative(
                velocity0.data, older_u, dt0, self.ddt0, steps, oc_coeff
            ),
            dphi0=_cn_face(
                phi0, older_phi, phi_dt0, self.dphi0, steps, oc_coeff
            ),
            ub=_cn_boundary_velocity(
                velocity0, older, dt0, self.ub, steps, oc_coeff
            ),
            steps=steps + 1,
            old=(velocity0, phi0),
        )


@final
class TimeDerivative(IDdtOperator):
    """Time discretisation and its consistent pressure-flux correction."""

    def __init__(self, scheme: DdtScheme, *, oc_coeff: float = 1.0) -> None:
        self.scheme = scheme
        self.oc_coeff = oc_coeff

    @override
    def assemble(
        self,
        field: CellField,
        dt: float,
        *,
        r_delta_t: Tensor | CellField | None = None,
        memory: CrankNicolsonMemory | None = None,
    ) -> FvMatrix:
        scheme, oc_coeff = self.scheme, self.oc_coeff
        _assert_positive_dt(dt)
        grid = field.grid
        if scheme is DdtScheme.STEADY_STATE:
            return FvMatrix.zeros(grid, field.component_shape)
        old = field.old_time
        if old is None:
            raise ValueError("ddt requires store_old_time")
        volume = grid.cell_volumes

        match scheme:
            case DdtScheme.EULER:
                # V (psi - psi_old) / dt = diag * psi - source.
                diagonal = volume / dt
                source = broadcast_to(volume, old.data) * (old.data / dt)
            case DdtScheme.BACKWARD:
                # V (a psi - b psi_old + c psi_older) / dt.
                a, b, c = _backward_coefficients(field, dt)
                history = b * old.data
                if c != 0.0:
                    assert old.old_time is not None
                    history = history - c * old.old_time.data
                diagonal = volume * (a / dt)
                source = broadcast_to(volume, history) * (history / dt)
            case DdtScheme.LOCAL_EULER:
                if r_delta_t is None:
                    raise ValueError("localEuler ddt needs r_delta_t")
                rate = _cell_r_delta_t(field, r_delta_t)
                diagonal = volume * rate
                source = broadcast_to(volume, old.data) * (
                    broadcast_to(rate, old.data) * old.data
                )
            case DdtScheme.CRANK_NICOLSON:
                if memory is None:
                    raise ValueError(
                        "CrankNicolson ddt requires the history of its unknown"
                    )
                scale = _off_centre_scale(oc_coeff)
                if memory.old is not old:
                    raise ValueError(
                        "CrankNicolson history was not advanced after "
                        "store_old_time"
                    )
                derivative = memory.ddt0
                assert derivative is not None
                rate = (1.0 if memory.steps == 1 else 1.0 + oc_coeff) / dt
                density = rate * old.data + scale * derivative
                diagonal = volume * rate
                source = broadcast_to(volume, density) * density
            case _:
                assert_never(scheme)
        return FvMatrix(
            grid,
            diagonal,
            volume.new_zeros(grid.num_internal_faces),
            volume.new_zeros(grid.num_internal_faces),
            source,
        )

    @override
    def correct_flux(
        self,
        velocity: CellField,
        phi: FaceField,
        dt: float,
        *,
        r_delta_t: Tensor | CellField | None = None,
        memory: DdtCorrMemory | None = None,
    ) -> FaceField:
        scheme, oc_coeff = self.scheme, self.oc_coeff
        _assert_positive_dt(dt)
        assert_compatible(
            phi.dimension, velocity.dimension * dimArea, "ddtCorr flux"
        )
        if scheme is DdtScheme.STEADY_STATE:
            return FaceField.zeros(
                velocity.grid, dimension=phi.dimension / dimTime
            )
        velocity0, phi0 = velocity.old_time, phi.old_time
        if velocity0 is None or phi0 is None:
            raise ValueError("ddtCorr requires store_old_time on U and phi")
        mismatch = _phi_minus_flux(velocity0, phi0)
        coupling = _open_coupling(phi0, mismatch, velocity0)
        match scheme:
            case DdtScheme.EULER:
                history = mismatch.scale(1.0 / dt).with_dimension(
                    phi.dimension / dimTime
                )
            case DdtScheme.BACKWARD:
                _, b, c = _backward_coefficients(velocity, dt)
                history = mismatch.scale(b)
                if c != 0.0:
                    velocity00, phi00 = velocity0.old_time, phi0.old_time
                    if (
                        velocity00 is None
                        or phi00 is None
                        or velocity.delta_t0 != phi.delta_t0
                    ):
                        raise ValueError(
                            "backward ddtCorr needs synchronised U/phi history"
                        )
                    history = history - _phi_minus_flux(
                        velocity00, phi00
                    ).scale(c)
                history = history.scale(1.0 / dt).with_dimension(
                    phi.dimension / dimTime
                )
            case DdtScheme.LOCAL_EULER:
                if r_delta_t is None:
                    raise ValueError("localEuler ddtCorr needs r_delta_t")
                rate = _face_r_delta_t(
                    velocity, _cell_r_delta_t(velocity, r_delta_t)
                )
                history = rate * mismatch
            case DdtScheme.CRANK_NICOLSON:
                history = _cn_corr(
                    velocity0,
                    phi0,
                    dt,
                    oc_coeff,
                    memory,
                )
            case _:
                assert_never(scheme)
        return coupling * history


def ddt(
    field: CellField,
    dt: float,
    scheme: DdtScheme = DdtScheme.EULER,
    *,
    oc_coeff: float = 1.0,
    r_delta_t: Float[Tensor, " C"] | CellField | None = None,
    memory: CrankNicolsonMemory | None = None,
) -> FvMatrix:
    """Implicit time derivative with stationary cell volumes.

    The previous values are ``field.old_time``, as in ``fvm::ddt``.
    ``steadyState`` is a zero matrix.  ``localEuler`` reads the cell
    reciprocal ``r_delta_t`` (OpenFOAM ``localRDeltaT``).  ``CrankNicolson``
    reads ``memory``, advanced with :meth:`CrankNicolsonMemory.advance`
    after ``store_old_time``.

    Parameters
    ----------
    field : CellField
        Unknown at the new time.  Its ``old_time`` is required except for
        ``steadyState``.
    dt : float
        Current time step.
    scheme : DdtScheme
        One of the ``ddtSchemes`` names.
    oc_coeff : float, optional
        Crank-Nicolson off-centering coefficient in ``[0, 1]``.  ``0`` is
        Euler and ``1`` is fully centred.
    r_delta_t : Tensor or CellField, optional
        Reciprocal local time step, one value per cell.
    memory : CrankNicolsonMemory, optional
        Required for Crank-Nicolson: the history advanced for this step's
        ``old_time``.
    """
    return TimeDerivative(scheme, oc_coeff=oc_coeff).assemble(
        field, dt, r_delta_t=r_delta_t, memory=memory
    )


def ddt_corr(
    velocity: CellField,
    phi: FaceField,
    dt: float,
    scheme: DdtScheme = DdtScheme.EULER,
    *,
    oc_coeff: float = 1.0,
    r_delta_t: Float[Tensor, " C"] | CellField | None = None,
    memory: DdtCorrMemory | None = None,
) -> FaceField:
    """Face flux correction that keeps ``phi`` consistent with ``ddt(U)``.

    Euler and backward return
    ``coupling * (b phi0 - c phi00 - (b U0 - c U00)_f · Sf) / dt``.
    ``localEuler`` replaces ``1/dt`` with the interpolate of
    ``r_delta_t``.  ``CrankNicolson`` uses the same coupling on
    ``(rDt phi0 + offCentre(dphidt0)) - (rDt U0 + offCentre(ddt0))_f · Sf``
    and reads those derivatives from ``memory``, advanced with
    :meth:`DdtCorrMemory.advance`.  ``steadyState`` is zero.
    The old velocity and flux are ``U.old_time`` and ``phi.old_time``.
    Internal faces interpolate the cell velocity.  Boundary faces use
    the stored boundary velocity, including ``offCentre(ddt0)`` for
    Crank-Nicolson.  ``coupling`` uses only the first old level,
    ``1 - min(|phi0 - U0_f · Sf| / (|phi0| + SMALL), 1)``, and is zero
    where the velocity boundary condition ``fixesValue``
    (OpenFOAM ``fvc::ddtCorr``).

    Parameters
    ----------
    velocity : CellField
        Velocity whose ``old_time`` was corrected before it was stored.
    phi : FaceField
        Face flux, positive along ``Sf`` on single-sided faces.
    dt : float
        Current time step.
    scheme : DdtScheme
        One of the ``ddtSchemes`` names.
    oc_coeff : float, optional
        Crank-Nicolson off-centering coefficient in ``[0, 1]``.
    r_delta_t : Tensor or CellField, optional
        Reciprocal local time step, one value per cell.
    memory : DdtCorrMemory, optional
        Required for Crank-Nicolson: the ``ddtCorr`` history advanced
        for this step's ``old_time`` of ``U`` and ``phi``.

    Returns
    -------
    FaceField
        Flux correction on single-sided faces and boundary sides,
        with dimension ``[phi] / time``.
    """
    return TimeDerivative(scheme, oc_coeff=oc_coeff).correct_flux(
        velocity, phi, dt, r_delta_t=r_delta_t, memory=memory
    )


def _assert_positive_dt(dt: float) -> None:
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("Time step must be finite and positive")


def _backward_coefficients(
    field: CellField, dt: float
) -> tuple[float, float, float]:
    """Backward weights in ``(a x - b x_old + c x_older) / dt``.

    Use Euler weights until a second stored level exists.
    The caller has checked positive finite ``dt`` and stored history.
    """
    old = field.old_time
    assert old is not None
    if old.old_time is None:
        return 1.0, 1.0, 0.0
    dt0 = field.delta_t0
    if dt0 is None:
        raise ValueError("backward ddt needs delta_t0 from store_old_time")
    a = 1.0 + dt / (dt + dt0)
    c = (dt / dt0) * dt / (dt + dt0)
    return a, a + c, c


def _off_centre_scale(oc_coeff: float) -> float:
    """Validate and return the off-centering multiplier."""
    if not math.isfinite(oc_coeff) or not 0.0 <= oc_coeff <= 1.0:
        raise ValueError("CrankNicolson coefficient must be in [0, 1]")
    return oc_coeff


def _cn_old_derivative(
    old: Float[Tensor, " C *s"],
    older: Float[Tensor, " C *s"] | None,
    dt0: float | None,
    previous: Float[Tensor, " C *s"] | None,
    steps: int,
    oc_coeff: float,
) -> Float[Tensor, " C *s"]:
    """Old derivative: coef0*(old - older)/deltaT0 - ocCoeff*previous.

    The first stored derivative is zero. The next uses Euler's coef0=1;
    subsequent steps use coef0=1+ocCoeff. The caller validates ocCoeff.
    """
    if older is None:
        return torch.zeros_like(old)
    # Positive delta_t0 is guaranteed by store_old_time.
    if dt0 is None:
        raise ValueError("CrankNicolson needs delta_t0 from store_old_time")
    coef0 = 1.0 if steps <= 1 else 1.0 + oc_coeff
    base = torch.zeros_like(old) if previous is None else previous
    return (coef0 / dt0) * (old - older) - oc_coeff * base


def _cell_r_delta_t(
    field: CellField, r_delta_t: Float[Tensor, " C"] | CellField
) -> Float[Tensor, " C"]:
    """Cell-local ``rDeltaT`` of ``localEuler``."""
    if isinstance(r_delta_t, CellField):
        assert_compatible(r_delta_t.dimension, dimless / dimTime, "rDeltaT")
    rate = r_delta_t.data if isinstance(r_delta_t, CellField) else r_delta_t
    if rate.shape != (field.grid.num_cells,):
        raise ValueError("localEuler rDeltaT must be one value per cell")
    return rate


# ---------------------------------------------------------------------------
# ddtCorr face helpers
# ---------------------------------------------------------------------------
def _single_flux(field: CellField) -> Float[Tensor, " Fs"]:
    """``interpolate(field) · Sf`` on single-sided faces."""
    if field.component_shape != (3,):
        raise ValueError(
            "ddtCorr interpolates a velocity, "
            + f"got component shape {field.component_shape}"
        )
    face = interpolate(field)
    return torch.einsum("nj,nj->n", face.single, field.grid.internal.Sf_s)


def _boundary_velocity(field: CellField) -> FaceField:
    """Return stored boundary velocity with zero internal face values."""
    boundary = field.boundary
    if boundary is None or boundary.values is None:
        raise ValueError("ddtCorr requires a corrected velocity boundary")
    psi = boundary.values.psi
    return psi.with_single(torch.zeros_like(psi.single))


def _phi_minus_flux(velocity: CellField, phi: FaceField) -> FaceField:
    """``phi - U_f · Sf`` on internal faces and the boundary velocity."""
    boundary = _boundary_velocity(velocity).dot_Sf()
    return replace(
        phi,
        single=phi.single - _single_flux(velocity),
        domain=phi.domain - boundary.domain,
        immersed_owner=phi.immersed_owner - boundary.immersed_owner,
        immersed_neighbour=(
            phi.immersed_neighbour - boundary.immersed_neighbour
        ),
        old_time=None,
        delta_t0=None,
    )


def _fixed_value_mask(velocity: CellField) -> FaceField:
    """Zero on boundary faces whose condition fixes the velocity.

    The caller must already have a corrected velocity boundary.
    """
    grid = velocity.grid
    mask = FaceField.filled(grid, dimless, 1.0)
    boundary = velocity.boundary
    assert boundary is not None
    for name, condition in boundary.patches.items():
        if not condition.fixes_value:
            continue
        for patch_side in grid.patches[name]:
            mask = mask.scatter_boundary_side(
                patch_side.kind,
                patch_side.side,
                patch_side.idx,
                torch.zeros(
                    patch_side.num_faces,
                    dtype=grid.dtype,
                    device=grid.device,
                ),
            )
    return mask


def _open_coupling(
    phi: FaceField, mismatch: FaceField, velocity: CellField
) -> FaceField:
    """``fvcDdtPhiCoeff``, zero on patches that ``fixesValue``."""

    def factor(
        flux: Float[Tensor, " F"], corr: Float[Tensor, " F"]
    ) -> Float[Tensor, " F"]:
        small = small_like(flux)
        return 1.0 - torch.clamp(corr.abs() / (flux.abs() + small), max=1.0)

    mask = _fixed_value_mask(velocity)
    return replace(
        phi,
        single=factor(phi.single, mismatch.single),
        domain=factor(phi.domain, mismatch.domain) * mask.domain,
        immersed_owner=(
            factor(phi.immersed_owner, mismatch.immersed_owner)
            * mask.immersed_owner
        ),
        immersed_neighbour=(
            factor(phi.immersed_neighbour, mismatch.immersed_neighbour)
            * mask.immersed_neighbour
        ),
        dimension=dimless,
        old_time=None,
        delta_t0=None,
    )


def _face_r_delta_t(
    velocity: CellField, rate: Float[Tensor, " C"]
) -> FaceField:
    """Interpolate reciprocal local time step to faces.

    Boundary faces take the owner-cell value.
    """
    grid = velocity.grid
    face = FaceField.zeros(grid, dimless / dimTime).with_single(
        linear_face_values(grid, rate)
    )
    for kind, side in grid.boundary_keys:
        cells = grid.boundary_cells(kind, side)
        face = face.with_boundary_side(kind, side, rate[cells])
    return face


# ---------------------------------------------------------------------------
# Crank-Nicolson ddtCorr
# ---------------------------------------------------------------------------
def _cn_corr(
    velocity0: CellField,
    phi0: FaceField,
    dt: float,
    oc_coeff: float,
    memory: DdtCorrMemory | None,
) -> FaceField:
    """Crank-Nicolson flux difference, including boundary ``offCentre``."""
    if memory is None:
        raise ValueError("CrankNicolson ddtCorr requires its history")
    if memory.old is None or (
        memory.old[0] is not velocity0 or memory.old[1] is not phi0
    ):
        raise ValueError(
            "CrankNicolson ddtCorr history was not advanced after "
            "store_old_time"
        )
    scale = _off_centre_scale(oc_coeff)
    updated_u, updated_phi, updated_ub = memory.ddt0, memory.dphi0, memory.ub
    assert (
        updated_u is not None
        and updated_phi is not None
        and updated_ub is not None
    )
    r_dt = (1.0 if memory.steps == 1 else 1.0 + oc_coeff) / dt
    cell = r_dt * velocity0.data + scale * updated_u
    phi_face = _cn_weighted_sum(phi0, updated_phi, r_dt, scale)
    boundary = _boundary_velocity(velocity0)
    combined = _cn_weighted_sum(boundary, updated_ub, r_dt, scale)
    internal = phi_face.single - _single_flux(
        _cn_velocity_for_internal_flux(velocity0, cell)
    )
    face_flux = combined.dot_Sf()
    return replace(
        phi_face,
        single=internal,
        domain=phi_face.domain - face_flux.domain,
        immersed_owner=phi_face.immersed_owner - face_flux.immersed_owner,
        immersed_neighbour=(
            phi_face.immersed_neighbour - face_flux.immersed_neighbour
        ),
        old_time=None,
        delta_t0=None,
    )


def _cn_face(
    phi0: FaceField,
    older: FaceField | None,
    dt0: float | None,
    previous: FaceField | None,
    steps: int,
    oc_coeff: float,
) -> FaceField:
    """Update the flux derivative on single-sided faces and boundary sides."""
    stored = _face_sides(phi0)
    old_sides = _optional_face_sides(older)
    prior_sides = _optional_face_sides(previous)
    sides = [
        _cn_old_derivative(
            stored[index],
            old_sides[index],
            dt0,
            prior_sides[index],
            steps,
            oc_coeff,
        )
        for index in range(4)
    ]
    return FaceField(phi0.grid, *sides, dimension=phi0.dimension / dimTime)


def _face_sides(field: FaceField) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Single-sided faces, then the domain, owner, and neighbour sides."""
    return (
        field.single,
        field.domain,
        field.immersed_owner,
        field.immersed_neighbour,
    )


def _optional_face_sides(
    field: FaceField | None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    """``_face_sides``, or four missing sides when the field is absent."""
    if field is None:
        return (None, None, None, None)
    return _face_sides(field)


def _cn_boundary_velocity(
    velocity0: CellField,
    older: CellField | None,
    dt0: float | None,
    previous: FaceField | None,
    steps: int,
    oc_coeff: float,
) -> FaceField:
    """Update the boundary-velocity derivative, keeping internal faces zero."""
    current = _boundary_velocity(velocity0)
    old = None if older is None else _boundary_velocity(older)
    updated = FaceField.zeros(
        velocity0.grid,
        current.dimension / dimTime,
        current.component_shape,
        name=current.name,
    )
    for kind, side in velocity0.grid.boundary_keys:
        updated = updated.with_boundary_side(
            kind,
            side,
            _cn_old_derivative(
                current.boundary_side(kind, side),
                None if old is None else old.boundary_side(kind, side),
                dt0,
                None
                if previous is None
                else previous.boundary_side(kind, side),
                steps,
                oc_coeff,
            ),
        )
    return updated


def _cn_velocity_for_internal_flux(
    velocity: CellField, cell: Float[Tensor, " C *s"]
) -> CellField:
    """CN-weighted cell velocity with a zero boundary for ``U_f · Sf``.

    Internal-face interpolation must not pick up the boundary velocity;
    only the cell values feed ``_single_flux``.  The caller must already
    have a corrected velocity boundary.
    """
    blank = FaceField.zeros(
        velocity.grid,
        velocity.dimension / dimTime,
        velocity.component_shape,
    )
    boundary_correction = calculated_boundary(blank)
    assert velocity.boundary is not None
    return replace(
        velocity,
        data=cell,
        dimension=blank.dimension,
        boundary=replace(velocity.boundary, values=boundary_correction),
        old_time=None,
        prev_iter=None,
        delta_t0=None,
    )


def _cn_weighted_sum(
    left: FaceField, right: FaceField, left_scale: float, right_scale: float
) -> FaceField:
    """CN derivative blend; ``left_scale`` is a reciprocal time."""
    assert_compatible(
        left.dimension / dimTime, right.dimension, "CN derivative"
    )
    return replace(
        left,
        dimension=right.dimension,
        single=left_scale * left.single + right_scale * right.single,
        domain=left_scale * left.domain + right_scale * right.domain,
        immersed_owner=(
            left_scale * left.immersed_owner
            + right_scale * right.immersed_owner
        ),
        immersed_neighbour=(
            left_scale * left.immersed_neighbour
            + right_scale * right.immersed_neighbour
        ),
        old_time=None,
        delta_t0=None,
    )
