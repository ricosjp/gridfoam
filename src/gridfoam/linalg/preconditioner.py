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

The sweeps use detached factors, so each one is a fixed linear map of the
residual. The sweep runs without autograd, and
:func:`_with_transpose_gradient` attaches the transposed sweep as its
gradient, so an unrolled Krylov recurrence still differentiates through
the preconditioned step.
"""

from __future__ import annotations

from collections.abc import Callable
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

    _system: LduSystem
    _reciprocal: Float[Tensor, " C"]

    def __init__(self, system: LduSystem) -> None:
        self._system = system
        self._reciprocal = _symmetric_reciprocal(system)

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

    def _sweep(self, residual: Float[Tensor, " C"]) -> Tensor:
        """Forward and reverse ``upper`` sweeps."""
        return _sweep(
            self._system,
            self._reciprocal,
            residual,
            forward=self._system.upper.detach(),
            backward=self._system.upper.detach(),
        )


@final
class FdicPreconditioner(IPreconditioner):
    """Faster DIC variant that caches scaled off-diagonals.

    OpenFOAM name: ``FDICPreconditioner``.
    """

    _system: LduSystem
    _reciprocal: Float[Tensor, " C"]
    _upper_scale: Float[Tensor, " F"]
    _lower_scale: Float[Tensor, " F"]

    def __init__(self, system: LduSystem) -> None:
        self._system = system
        reciprocal = _symmetric_reciprocal(system)
        upper = system.upper.detach()
        self._reciprocal = reciprocal
        self._upper_scale = reciprocal[system.upper_addr] * upper
        self._lower_scale = reciprocal[system.lower_addr] * upper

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

    def _sweep(self, residual: Float[Tensor, " C"]) -> Tensor:
        """Forward ``rDuUpper`` and reverse ``rDlUpper`` sweeps."""
        return _sweep(
            self._system,
            self._reciprocal,
            residual,
            forward=self._upper_scale,
            backward=self._lower_scale,
            scaled=True,
        )


@final
class DiluPreconditioner(IPreconditioner):
    """Simplified incomplete LU for a non-symmetric matrix.

    OpenFOAM name: ``DILUPreconditioner``.
    """

    _system: LduSystem
    _reciprocal: Float[Tensor, " C"]

    def __init__(self, system: LduSystem) -> None:
        self._system = system
        self._reciprocal = _dilu_reciprocal(system)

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

    def _lower_first(self, residual: Float[Tensor, " C"]) -> Tensor:
        """Forward ``lower`` sweep and reverse ``upper`` sweep."""
        return _sweep(
            self._system,
            self._reciprocal,
            residual,
            forward=self._system.lower.detach(),
            backward=self._system.upper.detach(),
        )

    def _upper_first(self, residual: Float[Tensor, " C"]) -> Tensor:
        """Forward ``upper`` sweep and reverse ``lower`` sweep."""
        return _sweep(
            self._system,
            self._reciprocal,
            residual,
            forward=self._system.upper.detach(),
            backward=self._system.lower.detach(),
        )


type _Sweep = Callable[[Tensor], Tensor]


class _LinearSweep(torch.autograd.Function):
    """Linear map whose gradient is the given transposed map."""

    @staticmethod
    @override
    def forward(
        ctx: Any, residual: Tensor, sweep: _Sweep, transpose: _Sweep
    ) -> Tensor:
        ctx.transpose = transpose
        return sweep(residual.detach())

    @staticmethod
    @override
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor | None, ...]:
        return ctx.transpose(grad_outputs[0]), None, None


def _with_transpose_gradient(
    residual: Float[Tensor, " C"], sweep: _Sweep, transpose: _Sweep
) -> Float[Tensor, " C"]:
    """Apply ``sweep`` with ``transpose`` as its gradient.

    Parameters
    ----------
    residual : Tensor
        Residual to precondition, shape ``[C]``.
    sweep : callable
        Linear map applied to the detached residual.
    transpose : callable
        Transpose of ``sweep``, applied to the incoming gradient.

    Returns
    -------
    Tensor
        ``sweep(residual)``, differentiable in ``residual``.
    """
    if not residual.requires_grad:
        return sweep(residual)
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


def _sweep(
    system: LduSystem,
    reciprocal: Float[Tensor, " C"],
    residual: Float[Tensor, " C"],
    *,
    forward: Float[Tensor, " F"],
    backward: Float[Tensor, " F"],
    scaled: bool = False,
) -> Float[Tensor, " C"]:
    """One ILU substitution on the residual's device.

    ``scaled`` means the face arrays already include the reciprocal diagonal.
    """
    work = reciprocal * residual.detach()
    if system.n_faces == 0:
        return work
    lower_addr = system.lower_addr
    upper_addr = system.upper_addr
    forward_w = forward if scaled else reciprocal[upper_addr] * forward
    backward_w = backward if scaled else reciprocal[lower_addr] * backward
    for faces in system.graph.forward_levels:
        delta = forward_w[faces] * work[lower_addr[faces]]
        work.index_add_(0, upper_addr[faces], -delta)
    for faces in system.graph.backward_levels:
        delta = backward_w[faces] * work[upper_addr[faces]]
        work.index_add_(0, lower_addr[faces], -delta)
    return work
