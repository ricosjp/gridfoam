"""State a case carries through a step, and the completed step it returns.

:class:`CaseState` is the value the runner passes from one stage of a step
to the next: each stage reads one and returns a new one, as the flow
algorithm does with ``CouplingState``. :class:`RunState` is the completed
step returned to observers and writers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from torch import Tensor

from gridfoam.algorithm import CouplingState
from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import TimeHistory
from gridfoam.linalg.performance import SolveRecords
from gridfoam.meta.field_names import (
    NU,
    NU_EFF,
    NUT,
    PHI,
    PRESSURE,
    VELOCITY,
    FieldName,
)
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.post.diagnostics import ContinuityError
from gridfoam.post.forces import ForceResult
from gridfoam.runner.fields import initialise_flow


@dataclass(frozen=True, eq=False)
class CaseState:
    """Fields, fluxes, model state and histories of a case at one moment.

    Attributes
    ----------
    fields : mapping of FieldName to CellField
        Cell fields, read-only.
    fluxes : mapping of FieldName to FaceField
        Face fluxes, read-only.
    turbulence_state : TurbulenceState or None
        Molecular viscosity and transported turbulence fields; ``None``
        for an equations-only case.
    history : TimeHistory
        Crank-Nicolson histories.
    """

    fields: Mapping[FieldName, CellField]
    fluxes: Mapping[FieldName, FaceField] = field(
        default_factory=lambda: MappingProxyType({})
    )
    turbulence_state: TurbulenceState | None = None
    history: TimeHistory = field(default_factory=TimeHistory)

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", MappingProxyType(dict(self.fields)))
        object.__setattr__(self, "fluxes", MappingProxyType(dict(self.fluxes)))

    def with_fields(self, updates: Mapping[FieldName, CellField]) -> CaseState:
        """Copy with ``updates`` replacing or adding cell fields.

        Parameters
        ----------
        updates : mapping of FieldName to CellField
            New values; other fields are kept.

        Returns
        -------
        CaseState
            The updated state.
        """
        return replace(self, fields={**self.fields, **updates})

    def with_fluxes(self, updates: Mapping[FieldName, FaceField]) -> CaseState:
        """Copy with ``updates`` replacing or adding face fluxes.

        Parameters
        ----------
        updates : mapping of FieldName to FaceField
            New values; other fluxes are kept.

        Returns
        -------
        CaseState
            The updated state.
        """
        return replace(self, fluxes={**self.fluxes, **updates})

    def with_initial_flow(self, pressure_name: FieldName) -> CaseState:
        """Copy with ``phi`` formed from the velocity, as at startup.

        Inlet/outlet conditions are seeded with zero flux, the velocity
        is corrected and the pressure boundary evaluated; see
        :func:`~gridfoam.runner.fields.initialise_flow`.

        Parameters
        ----------
        pressure_name : FieldName
            Solved pressure, ``p`` or ``p_rgh``.

        Returns
        -------
        CaseState
            State with the corrected velocity, initialised pressure and
            the new ``phi``.
        """
        fields, phi = initialise_flow(self.fields, pressure_name)
        return self.with_fields(fields).with_fluxes({PHI: phi})

    def coupling(
        self, pressure_name: FieldName, turbulence: TurbulenceState
    ) -> CouplingState:
        """Flow-algorithm state holding these fields.

        Parameters
        ----------
        pressure_name : FieldName
            Solved pressure, ``p`` or ``p_rgh``.
        turbulence : TurbulenceState
            Model state of this step, whose ``nu`` starts as the
            effective viscosity.

        Returns
        -------
        CouplingState
            Velocity, pressure and ``phi`` as the unknowns; every other
            field, flux and the histories as named entries.
        """
        flow = (VELOCITY, pressure_name)
        return CouplingState(
            self.fields[VELOCITY],
            self.fields[pressure_name],
            self.fluxes[PHI],
            turbulence.nu,
            turbulence_state=turbulence,
            fields={n: f for n, f in self.fields.items() if n not in flow},
            fluxes={n: f for n, f in self.fluxes.items() if n != PHI},
            history=self.history,
        )

    def with_coupling(
        self, coupling: CouplingState, pressure_name: FieldName
    ) -> CaseState:
        """Copy with the flow, named fields and histories of ``coupling``.

        Model fields are not exposed; see :meth:`with_models`.

        Parameters
        ----------
        coupling : CouplingState
            Fields produced by the flow algorithm or one of its stages.
        pressure_name : FieldName
            Solved pressure, ``p`` or ``p_rgh``.

        Returns
        -------
        CaseState
            The updated state.
        """
        fields = {
            **self.fields,
            **coupling.fields,
            VELOCITY: coupling.velocity,
            pressure_name: coupling.pressure,
        }
        fluxes = {**self.fluxes, **coupling.fluxes, PHI: coupling.phi}
        return CaseState(
            fields, fluxes, coupling.turbulence_state, coupling.history
        )

    def with_models(self) -> CaseState:
        """Copy exposing the model fields for user equations and output.

        Returns
        -------
        CaseState
            ``nu``, the transported turbulence fields and, when set,
            ``nut`` and ``nuEff`` as cell fields.
        """
        return self.with_fields(model_fields(self.turbulence_state))


def model_fields(
    state: TurbulenceState | None,
) -> dict[FieldName, CellField]:
    """Cell fields a turbulence state exposes to equations and output.

    Parameters
    ----------
    state : TurbulenceState or None
        Model state, or ``None`` without a flow.

    Returns
    -------
    dict of FieldName to CellField
        ``nu``, the transported fields and, when set, ``nut`` and
        ``nuEff``; empty without a model state.
    """
    if state is None:
        return {}
    exposed = {NU: state.nu, **state.transported}
    for name, value in ((NUT, state.nut), (NU_EFF, state.nu_eff)):
        if value is not None:
            exposed[name] = value
    return exposed


@dataclass(frozen=True, eq=False)
class RunState:
    """Completed step with its fields and linear-solve records.

    ``converged`` means the entire steady run may stop. PIMPLE outer-loop
    convergence does not stop time advancement. The mappings are
    read-only; retaining states retains their field tensors.
    With Boussinesq heat, the configured pressure is the reduced ``p_rgh``.
    ``continuity`` contains the current diagnostic even on unwritten steps.
    ``forces`` is present only when forceCoeff was evaluated on this step.
    ``regions`` holds differentiable tensors on regionStatistics evaluation
    steps, and is empty on other steps. Keeping them retains their graphs.

    Attributes
    ----------
    index : int
        Step number, starting at one.
    time : float
        Simulation time after the step.
    delta_t : float
        Width of the step.
    fields : mapping of FieldName to CellField
        Cell fields after the step, read-only.
    fluxes : mapping of FieldName to FaceField
        Face fluxes after the step, read-only.
    records : tuple of SolveRecord
        Linear solves of the step, in order.
    converged : bool
        Whether a steady run met its residual control.
    pressure_name : FieldName
        Name of the solved pressure, ``p`` or ``p_rgh``.
    forces : ForceResult or None
        Forces evaluated on this step.
    continuity : ContinuityError or None
        Continuity diagnostic of this step.
    regions : mapping of str to Tensor
        Region statistics evaluated on this step, read-only.
    """

    index: int
    time: float
    delta_t: float
    fields: Mapping[FieldName, CellField]
    fluxes: Mapping[FieldName, FaceField]
    records: SolveRecords
    converged: bool
    pressure_name: FieldName = PRESSURE
    forces: ForceResult | None = None
    continuity: ContinuityError | None = None
    regions: Mapping[str, Tensor] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", MappingProxyType(dict(self.fields)))
        object.__setattr__(self, "fluxes", MappingProxyType(dict(self.fluxes)))
        object.__setattr__(
            self, "regions", MappingProxyType(dict(self.regions))
        )

    @property
    def velocity(self) -> CellField:
        """Velocity field after the completed step."""
        return self.fields[VELOCITY]

    @property
    def pressure(self) -> CellField:
        """Configured pressure field; ``p_rgh`` for Boussinesq flow."""
        return self.fields[self.pressure_name]

    @property
    def phi(self) -> FaceField:
        """Scalar volume flux after the completed step."""
        return self.fluxes[PHI]
