"""Contract for one turbulence model.

A model supplies the viscosity used by momentum and corrects its fields
after the pressure equation. Each concrete model implements this contract
itself.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from torch import Tensor

from gridfoam.core.fields import CellField, FaceField
from gridfoam.meta.enums import SolverGradMode
from gridfoam.physics.turbulence.state import TurbulenceState


class ITurbulenceModel(ABC):
    """Momentum viscosity and the correction after the pressure equation.

    The discretisation, linear solvers, operator weights and
    Crank-Nicolson histories are fixed for a case and belong to the
    implementation. Methods receive the evolving fields and the time step.
    """

    @abstractmethod
    def momentum_viscosity(
        self,
        state: TurbulenceState,
        velocity: CellField,
        phi: FaceField,
    ) -> TurbulenceState:
        """Return the viscosity state used by the momentum equation.

        A state that already carries ``nu_eff`` is returned unchanged, so a
        later iteration keeps the viscosity written by the previous
        correction. The first call builds it from the closure.

        Parameters
        ----------
        state : TurbulenceState
            Molecular viscosity and any transported fields.
        velocity : CellField
            Velocity used by the closure; inlet/outlet boundaries are
            corrected before evaluating a required gradient.
        phi : FaceField
            Scalar volume flux used to correct inlet/outlet boundaries.

        Returns
        -------
        TurbulenceState
            ``state`` with ``nut`` and ``nu_eff`` filled in.
        """
        ...

    @abstractmethod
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
        """Correct the turbulence state after the pressure equation.

        Steady flow omits ``dt``. A time step uses ``fvm::ddt`` and requires
        ``store_old_time`` on the transported fields. There is no ``fvOptions``
        contribution. A model that fixes near-wall cells does so before its
        transport equation is solved.

        Parameters
        ----------
        velocity : CellField
            Velocity after the pressure correction.
        phi : FaceField
            Scalar volume flux used to correct inlet/outlet boundaries.
        state : TurbulenceState
            Transported fields and the molecular viscosity.
        dt : float, optional
            Time step. Omitted for steady SIMPLE, which then has no
            ``fvm::ddt``.
        r_delta_t : Tensor or CellField, optional
            Reciprocal local time step for ``localEuler``.
        final : bool, optional
            Use the ``Final`` solver and relaxation entries.
        grad_mode : SolverGradMode, optional
            ``adjoint`` differentiates with one transposed solve.
            ``unrolled`` records a Krylov iteration.

        Returns
        -------
        TurbulenceState
            Updated fields, ``nut``, ``nu_eff`` and the linear-solve records.
        """
        ...
