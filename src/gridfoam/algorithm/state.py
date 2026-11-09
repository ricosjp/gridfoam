"""Fields and time-step data passed through one coupling step.

A coupling step reads a :class:`CouplingState` and a :class:`StepTime`
and returns a new :class:`CouplingState`. Neither object holds solver
settings; those belong to the algorithm and its stages.
"""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from gridfoam.core.fields import CellField, FaceField
from gridfoam.meta.field_names import FieldName
from gridfoam.physics.heat.radiation import RadiationState
from gridfoam.physics.turbulence.state import TurbulenceState


@dataclass(frozen=True)
class CouplingState:
    """Evolving fields of one pressure–velocity coupling step.

    Attributes
    ----------
    velocity : CellField
        Cell velocity.
    pressure : CellField
        Kinematic pressure with evaluated boundary values; ``p_rgh`` when
        Boussinesq heat is configured.
    phi : FaceField
        Scalar volume flux, positive along the face area vectors.
    nu_eff : CellField or float
        Effective kinematic viscosity. A turbulence model replaces it with
        the viscosity of ``turbulence_state``.
    turbulence_state : TurbulenceState or None
        Molecular viscosity and transported turbulence fields.
    temperature : CellField or None
        Temperature for the configured Boussinesq coupling.
    radiation : RadiationState or None
        P1 radiation state when radiation is configured.
    fields : dict of FieldName to CellField or None
        Additional named fields read by sources and models. The heat stage
        writes ``T``, ``rhok``, ``alphat`` and ``G`` into it.
    """

    velocity: CellField
    pressure: CellField
    phi: FaceField
    nu_eff: CellField | float
    turbulence_state: TurbulenceState | None = None
    temperature: CellField | None = None
    radiation: RadiationState | None = None
    fields: dict[FieldName, CellField] | None = None


@dataclass(frozen=True)
class StepTime:
    """Time-step widths of one coupling step.

    Attributes
    ----------
    dt : float or None
        Width of this step; ``None`` for a steady iteration.
    dt0 : float or None
        Width of the previous step, used to archive old time levels.
    r_delta_t : Tensor or CellField or None
        Cell-wise inverse time steps for ``localEuler``.
    """

    dt: float | None = None
    dt0: float | None = None
    r_delta_t: Tensor | CellField | None = None

    @classmethod
    def steady(cls) -> StepTime:
        """Time data of a steady iteration, without any time derivative.

        Returns
        -------
        StepTime
            Instance whose fields are all ``None``.
        """
        return cls()

    @classmethod
    def transient(
        cls,
        dt: float,
        dt0: float | None = None,
        r_delta_t: Tensor | CellField | None = None,
    ) -> StepTime:
        """Time data of a transient step.

        Parameters
        ----------
        dt : float
            Width of this step.
        dt0 : float, optional
            Width of the previous step. Defaults to ``dt``, as at startup.
        r_delta_t : Tensor or CellField, optional
            Cell-wise inverse time steps for ``localEuler``.

        Returns
        -------
        StepTime
            Instance with both widths set.
        """
        return cls(dt, dt if dt0 is None else dt0, r_delta_t)

    def require_transient(self) -> tuple[float, float]:
        """Return ``(dt, dt0)`` for a transient step.

        Returns
        -------
        dt : float
            Width of this step.
        dt0 : float
            Width of the previous step.

        Raises
        ------
        ValueError
            ``dt`` or ``dt0`` is missing.
        """
        if self.dt is None or self.dt0 is None:
            raise ValueError("transient steps require dt and dt0")
        return self.dt, self.dt0
