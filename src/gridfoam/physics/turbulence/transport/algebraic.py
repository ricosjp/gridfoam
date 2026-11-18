"""Eddy viscosity without a turbulence transport equation."""

from __future__ import annotations

from collections.abc import Mapping

from torch import Tensor

from gridfoam.core.fields import CellField, FaceField
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.config.property import TurbulenceConfig
from gridfoam.meta.enums import EquationName, SolverGradMode
from gridfoam.meta.term_names import TermName
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.physics.turbulence.transport._assembly import (
    gradient_or_none,
    rebuild_nut_state,
    reuse_viscosity,
)
from gridfoam.physics.turbulence.transport.interfaces import ITurbulenceModel


class AlgebraicTransport(ITurbulenceModel):
    """Refresh eddy viscosity without solving turbulence transport equations.

    Used for laminar flow, disabled turbulence and algebraic LES closures
    such as Smagorinsky and WALE. Each correction rebuilds ``nut`` and
    ``nu_eff`` from the current flow and returns no linear-solve records.
    """

    def __init__(
        self,
        config: TurbulenceConfig,
        scheme: IDiscretization,
        solution: ISolverProvider,
        *,
        operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
        memories: Mapping[EquationName, CrankNicolsonMemory] | None = None,
    ) -> None:
        self.config = config
        self.scheme = scheme
        self.solution = solution
        self.operators = {} if operators is None else operators
        self.memories = memories

    def momentum_viscosity(
        self,
        state: TurbulenceState,
        velocity: CellField,
        phi: FaceField,
    ) -> TurbulenceState:
        return reuse_viscosity(self.config, state, velocity, phi, self.scheme)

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
        model = self.config
        return rebuild_nut_state(
            model,
            state,
            velocity,
            phi,
            gradient=gradient_or_none(model, velocity, phi, self.scheme),
            performances=(),
        )
