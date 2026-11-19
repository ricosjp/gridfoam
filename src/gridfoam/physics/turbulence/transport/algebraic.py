"""Closures whose eddy viscosity needs no transport equation.

Laminar flow, generalized-Newtonian flow and the algebraic LES models only
refresh ``nut`` and ``nu_eff`` from the current flow. One model,
:class:`AlgebraicTurbulence`, serves all of them; each closure differs
only in its ``nut`` formula and setup metadata.
"""

from __future__ import annotations

from typing import final, override

from torch import Tensor

from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolverContext
from gridfoam.meta.config.property import (
    GeneralizedNewtonianTurbulence,
    SigmaTurbulence,
    SmagorinskyTurbulence,
    StokesTurbulence,
    TurbulenceConfig,
    WALETurbulence,
)
from gridfoam.meta.enums import SolverGradMode
from gridfoam.physics.turbulence.closure import (
    SigmaEddyViscosity,
    SmagorinskyEddyViscosity,
    WaleEddyViscosity,
    ZeroEddyViscosity,
)
from gridfoam.physics.turbulence.models import TurbulenceModelInfo
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.physics.turbulence.transport.interfaces import ITurbulenceModel
from gridfoam.physics.turbulence.transport.spec import TurbulenceClosure
from gridfoam.physics.turbulence.transport.updater import EddyViscosityUpdater


@final
class AlgebraicTurbulence(ITurbulenceModel):
    """Refresh eddy viscosity without solving a transport equation.

    Each correction rebuilds ``nut`` and ``nu_eff`` from the current flow
    and returns no linear-solve records.

    Parameters
    ----------
    updater : EddyViscosityUpdater
        Formula of the closure and the ``nut`` refresh.
    """

    def __init__(self, updater: EddyViscosityUpdater) -> None:
        self.updater = updater

    @override
    def momentum_viscosity(
        self,
        state: TurbulenceState,
        velocity: CellField,
        phi: FaceField,
    ) -> TurbulenceState:
        return self.updater.momentum_viscosity(state, velocity, phi)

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
        updater = self.updater
        return updater.rebuild(
            state, velocity, phi, gradient=updater.gradient(velocity, phi)
        )


def algebraic_model(
    config: TurbulenceConfig,
    context: SolverContext,
    updater: EddyViscosityUpdater,
) -> ITurbulenceModel:
    """Model of every algebraic closure.

    Parameters
    ----------
    config : TurbulenceConfig
        Unused; the updater carries what the model reads.
    context : SolverContext
        Unused; the updater carries the discretisation.
    updater : EddyViscosityUpdater
        Formula of the closure and the ``nut`` refresh.

    Returns
    -------
    ITurbulenceModel
        :class:`AlgebraicTurbulence` around ``updater``.
    """
    return AlgebraicTurbulence(updater)


def laminar_model(
    config: TurbulenceConfig, context: SolverContext
) -> ITurbulenceModel:
    """``nut = 0`` for any closure, as with ``turbulence off``.

    Parameters
    ----------
    config : TurbulenceConfig
        Closure settings; only the molecular viscosity is read.
    context : SolverContext
        Discretisation, unused without a gradient.

    Returns
    -------
    ITurbulenceModel
        :class:`AlgebraicTurbulence` with zero eddy viscosity.
    """
    return AlgebraicTurbulence(
        EddyViscosityUpdater(
            config, context, ZeroEddyViscosity(), needs_gradient=False
        )
    )


def _zero(config: TurbulenceConfig) -> ZeroEddyViscosity:
    return ZeroEddyViscosity()


_ALGEBRAIC_LES = TurbulenceModelInfo(needs_gradient=True)

STOKES = TurbulenceClosure(
    StokesTurbulence, TurbulenceModelInfo(), _zero, algebraic_model
)
GENERALIZED_NEWTONIAN = TurbulenceClosure(
    GeneralizedNewtonianTurbulence,
    TurbulenceModelInfo(needs_gradient=True),
    _zero,
    algebraic_model,
)
SMAGORINSKY = TurbulenceClosure(
    SmagorinskyTurbulence,
    _ALGEBRAIC_LES,
    SmagorinskyEddyViscosity,
    algebraic_model,
)
WALE = TurbulenceClosure(
    WALETurbulence, _ALGEBRAIC_LES, WaleEddyViscosity, algebraic_model
)
SIGMA = TurbulenceClosure(
    SigmaTurbulence, _ALGEBRAIC_LES, SigmaEddyViscosity, algebraic_model
)
