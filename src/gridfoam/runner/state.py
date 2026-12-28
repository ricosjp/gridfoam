"""State a case carries through a step, and the completed step it returns.

Each stage reads a :class:`SimulationState` and returns a new one.
The simulation keeps the updated state for the next step and returns
a :class:`StepResult` to observers and writers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from torch import Tensor

from gridfoam.algorithm.state import CouplingState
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
from gridfoam.post.diagnostics.collector import ContinuityError
from gridfoam.post.forces.evaluator import ForceResult
from gridfoam.runner.fields import initialize_flow


@dataclass(frozen=True, eq=False)
class SimulationState:
    """Fields, fluxes, model state and histories used to advance a simulation.

    The ``with_*`` methods return a new state. Assign it to ``case.state``
    to change the fields used by the next step.

    Attributes
    ----------
    fields : mapping of FieldName to CellField
        Read-only mapping of field names to cell values.
    fluxes : mapping of FieldName to FaceField
        Read-only mapping of flux names to face values.
    turbulence_state : TurbulenceState or None
        Molecular viscosity and transported turbulence fields.
        An equations-only case uses ``None``.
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

    def with_fields(
        self, updates: Mapping[FieldName, CellField]
    ) -> SimulationState:
        """Return a new state with the specified cell fields added or replaced.

        To change the initial velocity or pressure, refresh the boundary
        values and face flux with :meth:`with_initial_flow` before stepping.

        Parameters
        ----------
        updates : mapping of FieldName to CellField
            Fields to add or replace by name. Other fields are preserved.

        Returns
        -------
        SimulationState
            State with unchanged fluxes and histories.

        Examples
        --------
        Give every cell an initial velocity in the x direction.

        >>> from gridfoam.runner import Runner
        >>> path = "examples/optimize/lid_velocity/case.yaml"
        >>> case = Runner.from_config(path).prepare()
        >>> u = case.fields["U"]
        >>> offset = u.data.new_tensor([0.1, 0.0, 0.0])
        >>> initial = u.with_data(u.data + offset)
        >>> state = case.state.with_fields({"U": initial})
        >>> case.state = state.with_initial_flow(case.pressure_name)
        >>> case.fields["U"].data[0].tolist()
        [0.1, 0.0, 0.0]
        """
        return replace(self, fields={**self.fields, **updates})

    def with_fluxes(
        self, updates: Mapping[FieldName, FaceField]
    ) -> SimulationState:
        """Copy with ``updates`` replacing or adding face fluxes.

        Parameters
        ----------
        updates : mapping of FieldName to FaceField
            New values; other fluxes are kept.

        Returns
        -------
        SimulationState
            The updated state.
        """
        return replace(self, fluxes={**self.fluxes, **updates})

    def with_initial_flow(self, pressure_name: FieldName) -> SimulationState:
        """Copy with ``phi`` formed from the velocity, as at startup.

        Inlet/outlet conditions are seeded with zero flux, the velocity
        is corrected and the pressure boundary evaluated; see
        :func:`~gridfoam.runner.fields.initialize_flow`.

        Parameters
        ----------
        pressure_name : FieldName
            Solved pressure, ``p`` or ``p_rgh``.

        Returns
        -------
        SimulationState
            State with the corrected velocity, initialized pressure and
            the new ``phi``.
        """
        fields, phi = initialize_flow(self.fields, pressure_name)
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
    ) -> SimulationState:
        """Copy with the flow, named fields and histories of ``coupling``.

        Read model fields from the current correction, even inside PIMPLE.

        Parameters
        ----------
        coupling : CouplingState
            Fields produced by the flow algorithm or one of its stages.
        pressure_name : FieldName
            Solved pressure, ``p`` or ``p_rgh``.

        Returns
        -------
        SimulationState
            The updated state.
        """
        fields = {
            **self.fields,
            **coupling.fields,
            VELOCITY: coupling.velocity,
            pressure_name: coupling.pressure,
        }
        fluxes = {**self.fluxes, **coupling.fluxes, PHI: coupling.phi}
        return SimulationState(
            fields, fluxes, coupling.turbulence_state, coupling.history
        ).with_models()

    def with_models(self) -> SimulationState:
        """Copy exposing the model fields for user equations and output.

        Returns
        -------
        SimulationState
            ``nu``, the transported turbulence fields and, when set,
            ``nut`` and ``nuEff`` as cell fields; unchanged without a
            model state.
        """
        state = self.turbulence_state
        if state is None:
            return self
        exposed = {NU: state.nu, **state.transported}
        for name, value in ((NUT, state.nut), (NU_EFF, state.nu_eff)):
            if value is not None:
                exposed[name] = value
        return self.with_fields(exposed)


@dataclass(frozen=True, eq=False)
class StepResult:
    """Inspect the fields, solver records and diagnostics of one completed step.

    The simulation keeps a :class:`SimulationState` for the next step.
    Both objects share field tensors. Avoid in-place tensor edits even
    though the mappings are read-only.

    :meth:`Simulation.step` returns the result before post-processing.
    :meth:`Runner.iterate` adds the configured diagnostics before yielding.

    Attributes
    ----------
    index : int
        Step number supplied to ``step``. The runner starts at one.
    time : float
        Simulation time after the step.
    delta_t : float
        Time step used for this update.
    fields : mapping of FieldName to CellField
        Read-only mapping of cell fields after the step.
    fluxes : mapping of FieldName to FaceField
        Read-only mapping of face fluxes after the step.
    records : tuple of SolveRecord
        Linear solves of the step, in order.
    converged : bool
        Whether the steady run met its stopping criteria. Convergence
        of the PIMPLE outer loop only ends corrections within a step.
    pressure_name : FieldName
        Name of the solved pressure, ``p`` or ``p_rgh``.
    grid_id : int
        Mesh snapshot that scopes the region IDs in this step's records.
    forces : ForceResult or None
        Force measurements, or ``None`` when ``forceCoeff`` did not run.
    continuity : ContinuityError or None
        Computed on every step when ``continuityError`` is enabled,
        including steps without CSV output. Otherwise ``None``.
    regions : mapping of str to Tensor
        Read-only mapping of ``regionStatistics`` samples. Empty when
        no samples were taken. Retaining tensors can keep their graphs alive.
    """

    index: int
    time: float
    delta_t: float
    fields: Mapping[FieldName, CellField]
    fluxes: Mapping[FieldName, FaceField]
    records: SolveRecords
    converged: bool
    pressure_name: FieldName = PRESSURE
    grid_id: int = field(default=0, kw_only=True)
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
        """Solved pressure field, ``p_rgh`` for Boussinesq flow."""
        return self.fields[self.pressure_name]

    @property
    def phi(self) -> FaceField:
        """Scalar volume flux after the completed step."""
        return self.fluxes[PHI]
