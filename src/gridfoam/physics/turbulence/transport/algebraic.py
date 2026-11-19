"""Closures whose eddy viscosity needs no transport equation.

Laminar flow, generalized-Newtonian flow and the algebraic LES models
only refresh ``nut`` and ``nu_eff`` from the current flow. Each closure
is a small :class:`AlgebraicTransport` subclass naming its metadata and
``nut`` formula.
"""

from __future__ import annotations

from typing import ClassVar, override

from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields import CellField, FaceField
from gridfoam.meta.config.property import (
    SigmaTurbulence,
    SmagorinskyTurbulence,
    TurbulenceConfig,
    WALETurbulence,
)
from gridfoam.meta.enums import SolverGradMode
from gridfoam.physics.turbulence.closure import (
    NutInputs,
    sigma_nut,
    smagorinsky_nut,
    wale_nut,
    zero_nut,
)
from gridfoam.physics.turbulence.models import TurbulenceModelInfo
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.physics.turbulence.transport.base import TurbulenceTransport

_ALGEBRAIC_LES = TurbulenceModelInfo(needs_gradient=True)


class AlgebraicTransport[C: TurbulenceConfig](TurbulenceTransport[C]):
    """Refresh eddy viscosity without solving turbulence transport equations.

    Each correction rebuilds ``nut`` and ``nu_eff`` from the current flow
    and returns no linear-solve records. Subclasses set ``info`` and
    ``eddy_viscosity``.
    """

    @override
    def correct(
        self,
        velocity: CellField,
        phi: FaceField,
        state: TurbulenceState,
        *,
        dt: float | None = None,
        r_delta_t: Tensor | CellField | None = None,
        final: bool = False,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    ) -> TurbulenceState:
        """Rebuild ``nut`` and ``nu_eff`` without a transport equation.

        The time-step arguments belong to the turbulence-model contract
        and are unused.

        Parameters
        ----------
        velocity : CellField
            Velocity passed to the eddy-viscosity closure.
        phi : FaceField
            Scalar volume flux used when boundaries are corrected.
        state : TurbulenceState
            Molecular viscosity and any fields the closure reads.
        dt : float, optional
            Unused time step kept by the turbulence-model contract.
        r_delta_t : Tensor or CellField, optional
            Unused reciprocal time step kept by the contract.
        final : bool, optional
            Unused solver-entry flag kept by the contract.
        grad_mode : SolverGradMode, optional
            Unused differentiation mode kept by the contract.

        Returns
        -------
        TurbulenceState
            ``state`` with rebuilt ``nut`` and ``nu_eff`` and no
            linear-solve records.
        """
        return self.rebuild(
            state,
            velocity,
            phi,
            gradient=self.closure_gradient(velocity, phi),
        )


class LaminarTransport(AlgebraicTransport[TurbulenceConfig]):
    """``nut = 0``: Stokes flow and any closure with ``turbulence off``."""

    info: ClassVar[TurbulenceModelInfo] = TurbulenceModelInfo()

    @override
    @classmethod
    def eddy_viscosity(
        cls, config: TurbulenceConfig, inputs: NutInputs
    ) -> Float[Tensor, " C"]:
        return zero_nut(config, inputs)


class GeneralizedNewtonianTransport(LaminarTransport):
    """``nut = 0`` with a strain-rate dependent molecular viscosity."""

    info: ClassVar[TurbulenceModelInfo] = TurbulenceModelInfo(
        needs_gradient=True
    )


class SmagorinskyTransport(AlgebraicTransport[SmagorinskyTurbulence]):
    """Smagorinsky LES (OpenFOAM ``Smagorinsky``)."""

    info: ClassVar[TurbulenceModelInfo] = _ALGEBRAIC_LES

    @override
    @classmethod
    def eddy_viscosity(
        cls, config: TurbulenceConfig, inputs: NutInputs
    ) -> Float[Tensor, " C"]:
        assert isinstance(config, SmagorinskyTurbulence)
        return smagorinsky_nut(config, inputs)


class WALETransport(AlgebraicTransport[WALETurbulence]):
    """Wall-adapting local eddy-viscosity LES (OpenFOAM ``WALE``)."""

    info: ClassVar[TurbulenceModelInfo] = _ALGEBRAIC_LES

    @override
    @classmethod
    def eddy_viscosity(
        cls, config: TurbulenceConfig, inputs: NutInputs
    ) -> Float[Tensor, " C"]:
        assert isinstance(config, WALETurbulence)
        return wale_nut(config, inputs)


class SigmaTransport(AlgebraicTransport[SigmaTurbulence]):
    """Nicoud sigma LES (OpenFOAM ``sigma``)."""

    info: ClassVar[TurbulenceModelInfo] = _ALGEBRAIC_LES

    @override
    @classmethod
    def eddy_viscosity(
        cls, config: TurbulenceConfig, inputs: NutInputs
    ) -> Float[Tensor, " C"]:
        assert isinstance(config, SigmaTurbulence)
        return sigma_nut(config, inputs)
