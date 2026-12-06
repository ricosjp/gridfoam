"""OpenFOAM LDU preconditioners.

``none`` copies the residual.  ``diagonal`` multiplies by the reciprocal
diagonal.  ``DIC`` and ``FDIC`` are the symmetric incomplete Cholesky
sweeps and read only ``upper``.  ``DILU`` is the asymmetric incomplete
LU sweep.  A forward face reads its lower cell and writes its upper
cell.  Faces are eliminated in the wavefront batches cached on the
:class:`~gridfoam.linalg.ldu.LduGraph`: a batch only reads cells that
earlier batches have finished, so it gives the same result as the
sequential OpenFOAM loop up to the order of floating-point additions.
``GAMG`` is
built in :mod:`gridfoam.linalg.gamg` so this module does not import the
multigrid solver.

Each ILU variant builds :class:`_IluSweep` values from detached factors,
so a sweep is a fixed linear map of the residual. The sweep runs without
autograd, and :func:`_with_transpose_gradient` attaches the transposed
sweep as its gradient, so an unrolled Krylov recurrence still
differentiates through the preconditioned step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast, final, override

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.linalg.interfaces import IPreconditioner
from gridfoam.linalg.ldu import LduSystem
from gridfoam.utils.safe import safe_reciprocal


@final
class NoPreconditioner(IPreconditioner):
    """Identity preconditioner: leave the residual unchanged.

    OpenFOAM name: ``noPreconditioner`` / ``none``.
    """

    @override
    def apply(self, residual: Float[Tensor, " C"]) -> Float[Tensor, " C"]:
        """Return a copy of ``residual``.

        Parameters
        ----------
        residual : Tensor
            Residual to copy, shape ``[C]``.

        Returns
        -------
        Tensor
            Clone of ``residual``.
        """
        return residual.clone()

    @override
    def apply_transpose(
        self, residual: Float[Tensor, " C"]
    ) -> Float[Tensor, " C"]:
        """Return a copy of ``residual``.

        Parameters
        ----------
        residual : Tensor
            Residual to copy, shape ``[C]``.

        Returns
        -------
        Tensor
            Clone of ``residual`` under the identity action.
        """
        return residual.clone()


@final
class DiagonalPreconditioner(IPreconditioner):
    """Jacobi preconditioner: scale by the reciprocal diagonal.

    A zero diagonal is an absent equation, such as a background cell
    sealed inside an immersed body.  Its reciprocal stays zero so the
    Krylov iteration does not turn that row into NaN.
    OpenFOAM name: ``diagonalPreconditioner``.
    """

    _reciprocal: Float[Tensor, " C"]

    def __init__(self, system: LduSystem) -> None:
        self._reciprocal = safe_reciprocal(system.diag.detach())

    @override
    def apply(self, residual: Float[Tensor, " C"]) -> Float[Tensor, " C"]:
        """Multiply by the reciprocal diagonal.

        Parameters
        ----------
        residual : Tensor
            Residual to scale, shape ``[C]``.

        Returns
        -------
        Tensor
            Residual multiplied by the reciprocal diagonal.
        """
        return self._reciprocal * residual

    @override
    def apply_transpose(
        self, residual: Float[Tensor, " C"]
    ) -> Float[Tensor, " C"]:
        """Multiply by the reciprocal diagonal.

        Parameters
        ----------
        residual : Tensor
            Residual to scale, shape ``[C]``.

        Returns
        -------
        Tensor
            Residual multiplied by the same reciprocal diagonal.
        """
        return self._reciprocal * residual


@final
class DicPreconditioner(IPreconditioner):
    """Simplified incomplete Cholesky for a symmetric matrix.

    OpenFOAM name: ``DICPreconditioner``.
    """

    _sweep: _IluSweep

    def __init__(self, system: LduSystem) -> None:
        upper = system.upper.detach()
        self._sweep = _IluSweep.of(
            system, _symmetric_reciprocal(system), upper, upper
        )

    @override
    def apply(self, residual: Float[Tensor, " C"]) -> Float[Tensor, " C"]:
        """Forward then reverse sweep with ``upper`` on both passes.

        Parameters
        ----------
        residual : Tensor
            Residual to precondition, shape ``[C]``.

        Returns
        -------
        Tensor
            Result of the forward and reverse ``upper`` sweeps.
        """
        # Symmetric: the sweep is its own transpose.
        return _with_transpose_gradient(residual, self._sweep, self._sweep)

    @override
    def apply_transpose(
        self, residual: Float[Tensor, " C"]
    ) -> Float[Tensor, " C"]:
        """Apply the DIC sweep, assuming a symmetric matrix.

        Parameters
        ----------
        residual : Tensor
            Residual to precondition, shape ``[C]``.

        Returns
        -------
        Tensor
            Result of :meth:`apply` on ``residual``.
        """
        return self.apply(residual)


@final
class FdicPreconditioner(IPreconditioner):
    """DIC with the off-diagonals scaled by ``rD`` once, at construction.

    Every :class:`_IluSweep` caches its scaled weights, so this gives the
    same result as :class:`DicPreconditioner`.
    OpenFOAM name: ``FDICPreconditioner``.
    """

    _sweep: _IluSweep

    def __init__(self, system: LduSystem) -> None:
        upper = system.upper.detach()
        self._sweep = _IluSweep.of(
            system, _symmetric_reciprocal(system), upper, upper
        )

    @override
    def apply(self, residual: Float[Tensor, " C"]) -> Float[Tensor, " C"]:
        """Forward ``rDuUpper`` sweep and reverse ``rDlUpper`` sweep.

        Parameters
        ----------
        residual : Tensor
            Residual to precondition, shape ``[C]``.

        Returns
        -------
        Tensor
            Result of the cached forward and reverse sweeps.
        """
        # Symmetric: the sweep is its own transpose.
        return _with_transpose_gradient(residual, self._sweep, self._sweep)

    @override
    def apply_transpose(
        self, residual: Float[Tensor, " C"]
    ) -> Float[Tensor, " C"]:
        """Apply the FDIC sweep, assuming a symmetric matrix.

        Parameters
        ----------
        residual : Tensor
            Residual to precondition, shape ``[C]``.

        Returns
        -------
        Tensor
            Result of :meth:`apply` on ``residual``.
        """
        return self.apply(residual)


@final
class DiluPreconditioner(IPreconditioner):
    """Simplified incomplete LU for a non-symmetric matrix.

    OpenFOAM name: ``DILUPreconditioner``.
    """

    _lower_first: _IluSweep
    _upper_first: _IluSweep

    def __init__(self, system: LduSystem) -> None:
        reciprocal = _dilu_reciprocal(system)
        lower, upper = system.lower.detach(), system.upper.detach()
        self._lower_first = _IluSweep.of(system, reciprocal, lower, upper)
        self._upper_first = _IluSweep.of(system, reciprocal, upper, lower)

    @override
    def apply(self, residual: Float[Tensor, " C"]) -> Float[Tensor, " C"]:
        """Forward ``lower`` sweep and reverse ``upper`` sweep.

        Parameters
        ----------
        residual : Tensor
            Residual to precondition, shape ``[C]``.

        Returns
        -------
        Tensor
            Result of the forward ``lower`` and reverse ``upper`` sweeps.
        """
        return _with_transpose_gradient(
            residual, self._lower_first, self._upper_first
        )

    @override
    def apply_transpose(
        self, residual: Float[Tensor, " C"]
    ) -> Float[Tensor, " C"]:
        """Forward ``upper`` sweep and reverse ``lower`` sweep.

        Parameters
        ----------
        residual : Tensor
            Residual to precondition, shape ``[C]``.

        Returns
        -------
        Tensor
            Result of the forward ``upper`` and reverse ``lower`` sweeps.
        """
        return _with_transpose_gradient(
            residual, self._upper_first, self._lower_first
        )


class _LinearSweep(torch.autograd.Function):
    """Linear map whose gradient is the given transposed map."""

    @staticmethod
    @override
    def forward(
        ctx: Any, residual: Tensor, sweep: _IluSweep, transpose: _IluSweep
    ) -> Tensor:
        ctx.transpose = transpose
        return sweep.apply(residual.detach())

    @staticmethod
    @override
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor | None, ...]:
        return ctx.transpose.apply(grad_outputs[0]), None, None


def _with_transpose_gradient(
    residual: Float[Tensor, " C"], sweep: _IluSweep, transpose: _IluSweep
) -> Float[Tensor, " C"]:
    """Apply ``sweep`` with ``transpose`` as its gradient.

    Parameters
    ----------
    residual : Tensor
        Residual to precondition, shape ``[C]``.
    sweep : _IluSweep
        Linear map applied to the detached residual.
    transpose : _IluSweep
        Transpose of ``sweep``, applied to the incoming gradient.

    Returns
    -------
    Tensor
        ``sweep.apply(residual)``, differentiable in ``residual``.
    """
    if not residual.requires_grad:
        return sweep.apply(residual)
    return cast(Tensor, _LinearSweep.apply(residual, sweep, transpose))


def _symmetric_reciprocal(system: LduSystem) -> Float[Tensor, " C"]:
    """``rD[upper] -= upper^2 / rD[lower]``, then reciprocate."""
    upper = system.upper.detach()
    return _factor_reciprocal(system, upper * upper)


def _dilu_reciprocal(system: LduSystem) -> Float[Tensor, " C"]:
    """``rD[upper] -= upper * lower / rD[lower]``, then reciprocate."""
    return _factor_reciprocal(
        system, system.upper.detach() * system.lower.detach()
    )


def _factor_reciprocal(
    system: LduSystem, numerator: Float[Tensor, " F"]
) -> Float[Tensor, " C"]:
    """Eliminate ``numerator / rD[lower]`` into the upper cell."""
    reciprocal = system.diag.detach().clone()
    if system.n_faces == 0:
        return 1.0 / reciprocal
    lower = system.lower_addr
    upper = system.upper_addr
    for faces in system.graph.forward_levels:
        delta = numerator[faces] / reciprocal[lower[faces]]
        reciprocal.index_add_(0, upper[faces], -delta)
    return 1.0 / reciprocal


@final
@dataclass(frozen=True)
class _IluSweep:
    """One ILU substitution with face weights scaled by ``rD``.

    Attributes
    ----------
    system : LduSystem
        Addressing and wavefront levels of the matrix.
    reciprocal : Tensor
        Reciprocal factored diagonal ``rD``.
    forward : Tensor
        ``rD[upper] * coefficient`` of each face in the forward sweep.
    backward : Tensor
        ``rD[lower] * coefficient`` of each face in the reverse sweep.
    """

    system: LduSystem
    reciprocal: Float[Tensor, " C"]
    forward: Float[Tensor, " F"]
    backward: Float[Tensor, " F"]

    @classmethod
    def of(
        cls,
        system: LduSystem,
        reciprocal: Float[Tensor, " C"],
        forward: Float[Tensor, " F"],
        backward: Float[Tensor, " F"],
    ) -> _IluSweep:
        """Scale the face coefficients of both sweeps by ``rD``.

        Parameters
        ----------
        system : LduSystem
            Addressing and wavefront levels of the matrix.
        reciprocal : Tensor
            Reciprocal factored diagonal ``rD``.
        forward : Tensor
            Face coefficient of the forward sweep.
        backward : Tensor
            Face coefficient of the reverse sweep.

        Returns
        -------
        _IluSweep
            The sweep with OpenFOAM's ``rDuUpper`` / ``rDlUpper`` weights.
        """
        return cls(
            system,
            reciprocal,
            reciprocal[system.upper_addr] * forward,
            reciprocal[system.lower_addr] * backward,
        )

    def apply(self, residual: Float[Tensor, " C"]) -> Float[Tensor, " C"]:
        """Substitute forward then in reverse on the residual's device.

        Parameters
        ----------
        residual : Tensor
            Residual to precondition, shape ``[C]``.

        Returns
        -------
        Tensor
            Preconditioned residual.
        """
        work = self.reciprocal * residual.detach()
        system = self.system
        if system.n_faces == 0:
            return work
        lower_addr = system.lower_addr
        upper_addr = system.upper_addr
        for faces in system.graph.forward_levels:
            delta = self.forward[faces] * work[lower_addr[faces]]
            work.index_add_(0, upper_addr[faces], -delta)
        for faces in system.graph.backward_levels:
            delta = self.backward[faces] * work[upper_addr[faces]]
            work.index_add_(0, lower_addr[faces], -delta)
        return work
