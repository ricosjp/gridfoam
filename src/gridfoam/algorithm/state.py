"""Fields and time-step data passed through one coupling step.

A coupling step reads a :class:`CouplingState` and a :class:`StepTime`
and returns a new :class:`CouplingState`. Neither object holds solver
settings; those belong to the algorithm and its stages.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from torch import Tensor

from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import TimeLevel
from gridfoam.fv.operators.ddt import CrankNicolsonMemory, DdtCorrMemory
from gridfoam.meta.field_names import FieldName
from gridfoam.physics.turbulence.state import TurbulenceState


@dataclass(frozen=True)
class CouplingState:
    """Evolving fields of one pressure–velocity coupling step.

    Velocity, pressure and flux are the unknowns every algorithm owns.
    Every other field lives in ``fields`` or ``fluxes`` under its OpenFOAM
    name, so a coupled stage can add its own without changing this class.

    Attributes
    ----------
    velocity : CellField
        Cell velocity.
    pressure : CellField
        Kinematic pressure with evaluated boundary values; ``p_rgh`` when
        Boussinesq heat is configured.
    phi : FaceField
        Scalar volume flux, positive along the face area vectors.
    nu_eff : CellField
        Effective kinematic viscosity. A turbulence model replaces it with
        the viscosity of ``turbulence_state``.
    turbulence_state : TurbulenceState or None
        Molecular viscosity and transported turbulence fields.
    fields : mapping of FieldName to CellField
        Other named cell fields, read-only. Coupled stages read and
        replace entries such as ``T``, ``rhok``, ``alphat`` and ``G``.
    fluxes : mapping of FieldName to FaceField
        Other named face fields, read-only, such as the wall flux ``qr``.
    memories : mapping of FieldName to CrankNicolsonMemory
        Crank-Nicolson histories keyed by the unknown's name. The time
        archive advances them once per step; solves only read them.
    ddt_corr : DdtCorrMemory or None
        Crank-Nicolson ``ddtCorr`` history of ``U`` and ``phi``, created
        by the time archive on the first step that needs it.
    """

    velocity: CellField
    pressure: CellField
    phi: FaceField
    nu_eff: CellField
    turbulence_state: TurbulenceState | None = None
    fields: Mapping[FieldName, CellField] = field(
        default_factory=lambda: MappingProxyType({})
    )
    fluxes: Mapping[FieldName, FaceField] = field(
        default_factory=lambda: MappingProxyType({})
    )
    memories: Mapping[FieldName, CrankNicolsonMemory] = field(
        default_factory=lambda: MappingProxyType({})
    )
    ddt_corr: DdtCorrMemory | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", MappingProxyType(dict(self.fields)))
        object.__setattr__(self, "fluxes", MappingProxyType(dict(self.fluxes)))
        object.__setattr__(
            self, "memories", MappingProxyType(dict(self.memories))
        )

    def time_level(self, time: StepTime) -> TimeLevel:
        """Time-derivative inputs of this state's equations in ``time``.

        Parameters
        ----------
        time : StepTime
            Step widths and local time steps.

        Returns
        -------
        TimeLevel
            ``time.dt``, ``time.r_delta_t`` and this state's histories.
        """
        return TimeLevel(
            time.dt, time.r_delta_t, self.memories, self.ddt_corr
        )

    def with_fields(
        self, updates: Mapping[FieldName, CellField]
    ) -> CouplingState:
        """Copy with ``updates`` replacing or adding named cell fields.

        Parameters
        ----------
        updates : mapping of FieldName to CellField
            New values; other fields are kept.

        Returns
        -------
        CouplingState
            The updated state.
        """
        return replace(self, fields={**self.fields, **updates})

    def with_fluxes(
        self, updates: Mapping[FieldName, FaceField]
    ) -> CouplingState:
        """Copy with ``updates`` replacing or adding named face fields.

        Parameters
        ----------
        updates : mapping of FieldName to FaceField
            New values; other fluxes are kept.

        Returns
        -------
        CouplingState
            The updated state.
        """
        return replace(self, fluxes={**self.fluxes, **updates})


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
