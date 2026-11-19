"""Advance prepared fields through flow and user-equation stages.

One :meth:`Simulation.step`::

    archive_equations               transient user scalars
    solve_equations                 beforeMomentum
    IFlowAlgorithm.step             afterPressure equations run in its hook
    solve_equations                 afterTurbulence
    residual control                SIMPLE only
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import override

import fluxel

from gridfoam.algorithm import (
    CouplingState,
    IAfterPressureCorrection,
    IFlowAlgorithm,
    StepTime,
)
from gridfoam.algorithm.result import SolveRecord, residuals_met
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.interface import IGrid
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.config.property import ArrheniusFactor
from gridfoam.meta.config.type import Float3
from gridfoam.meta.enums import EquationName, EquationStage
from gridfoam.meta.field_names import (
    INCIDENT_RADIATION,
    NU,
    NU_EFF,
    NUT,
    PHI,
    PRESSURE,
    QR,
    VELOCITY,
    FieldName,
    field_name,
)
from gridfoam.physics.flow.viscosity import kinematic_viscosity
from gridfoam.physics.heat.radiation import RadiationState
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.runner._equations import (
    R_DELTA_T,
    archive_equations,
    solve_equations,
)
from gridfoam.runner._remesh import transfer_simulation
from gridfoam.runner.interfaces import ICase, IMeshBuilder
from gridfoam.runner.state import RunState

_MEMORY_EQUATIONS = (
    EquationName.MOMENTUM,
    EquationName.TEMPERATURE,
    EquationName.TURBULENT_KINETIC_ENERGY,
    EquationName.DISSIPATION_RATE,
    EquationName.MODIFIED_VISCOSITY,
)


class _AfterPressureEquations(IAfterPressureCorrection):
    """User equations configured to run after a pressure correction."""

    def __init__(self, simulation: Simulation, dt: float) -> None:
        self._simulation = simulation
        self._dt = dt

    @override
    def __call__(
        self, state: CouplingState, records: list[SolveRecord]
    ) -> CouplingState:
        """Store the corrected flow and return the equations solved on it."""
        simulation = self._simulation
        simulation.store_coupling_state(state)
        before = dict(simulation.fields)
        solve_equations(
            simulation, EquationStage.AFTER_PRESSURE, self._dt, records
        )
        solved = {
            name: value
            for name, value in simulation.fields.items()
            if before.get(name) is not value
        }
        return state.with_fields(solved)


@dataclass
class Simulation(ICase):
    """Case dependencies and the current fields, owned by one run.

    Build with :meth:`create`; ``initialise_models`` then sets the flux,
    models and ``algorithm``.

    Attributes
    ----------
    config : GridfoamConfig
        Validated case settings.
    mesh : IMeshBuilder
        Owner of the current grid.
    fields : dict of FieldName to CellField
        Current cell fields.
    scheme : FvDiscretization
        ``fvSchemes`` lookup.
    solution : SolverProvider
        Linear solvers and relaxation factors.
    algorithm : IFlowAlgorithm or None
        Pressure–velocity driver; ``None`` for an equations-only case.
    fluxes : dict of FieldName to FaceField
        Current face fluxes.
    turbulence_state : TurbulenceState or None
        Molecular viscosity and transported turbulence fields.
    radiation : RadiationState or None
        P1 radiation state.
    memories : dict of EquationName to CrankNicolsonMemory
        Crank-Nicolson histories of the flow equations.
    equation_memories : dict of str to CrankNicolsonMemory
        Crank-Nicolson histories of the user equations.
    pressure_name : FieldName
        Solved pressure, ``p`` or ``p_rgh``.
    initial_residuals : dict of str to float or None
        First-iteration residuals for SIMPLE relative control.
    """

    config: GridfoamConfig
    mesh: IMeshBuilder
    fields: dict[FieldName, CellField]
    scheme: FvDiscretization
    solution: SolverProvider
    algorithm: IFlowAlgorithm | None = None
    fluxes: dict[FieldName, FaceField] = field(default_factory=dict)
    turbulence_state: TurbulenceState | None = None
    radiation: RadiationState | None = None
    memories: dict[EquationName, CrankNicolsonMemory] = field(
        default_factory=dict
    )
    equation_memories: dict[str, CrankNicolsonMemory] = field(
        default_factory=dict
    )
    pressure_name: FieldName = PRESSURE
    initial_residuals: dict[str, float] | None = None

    @classmethod
    def create(
        cls,
        config: GridfoamConfig,
        mesh: IMeshBuilder,
        fields: dict[FieldName, CellField],
    ) -> Simulation:
        """Case with fresh solvers and histories, before model assembly.

        Parameters
        ----------
        config : GridfoamConfig
            Validated case settings.
        mesh : IMeshBuilder
            Owner of the grid the fields live on.
        fields : dict of FieldName to CellField
            Initial cell fields.

        Returns
        -------
        Simulation
            Case whose models are not assembled yet.
        """
        sim = config.simulator
        return cls(
            config,
            mesh,
            fields,
            FvDiscretization(sim.fv_schemes),
            SolverProvider(sim.fv_solution),
            memories={
                name: CrankNicolsonMemory() for name in _MEMORY_EQUATIONS
            },
            equation_memories={
                spec.name: CrankNicolsonMemory() for spec in sim.equations
            },
        )

    @property
    def steady(self) -> bool:
        """Whether ``fvSolution`` selects steady SIMPLE iterations."""
        return self.config.simulator.fv_solution.SIMPLE is not None

    @override
    def remesh(
        self,
        target_level: int | None = None,
        refinement_regions: list[tuple[Float3, Float3, int]] | None = None,
        translation: Float3 | None = None,
        rotation_axis: fluxel.Axis | Float3 | None = None,
        rotation_angle: float | None = None,
        *,
        degrees: bool = False,
        rotation_quaternion: Sequence[float] | None = None,
        warn_outside_refinement: bool = True,
    ) -> IGrid:
        """Remesh and transfer the configured case for the next time step.

        Requires ``fluxel.motion: dynamic``. All cell fields use nearest
        old-cell samples. Boundary conditions, phi, wall distances and
        model coefficients are rebuilt. Histories and steady convergence
        restart; the caller's time and step number do not change.

        Parameters
        ----------
        target_level : int, optional
            Leaf refinement level, or the stored level when omitted.
        refinement_regions : list of (Float3, Float3, int), optional
            Replacement ``(min, max, level)`` boxes, or the stored regions
            when omitted.
        translation : Float3, optional
            Translation applied to the immersed boundary.
        rotation_axis : fluxel.Axis or Float3, optional
            Axis of a rigid rotation, used with ``rotation_angle`` unless
            a quaternion is given.
        rotation_angle : float, optional
            Rotation magnitude about ``rotation_axis``.
        degrees : bool, optional
            Interpret ``rotation_angle`` in degrees instead of radians.
        rotation_quaternion : sequence of float, optional
            Rotation quaternion used instead of the axis-angle pair.
        warn_outside_refinement : bool, optional
            Warn when the immersed surface leaves the refinement boxes.

        Returns
        -------
        IGrid
            Grid after remesh and field transfer, ready for the next step.

        Raises
        ------
        ValueError
            The mesh is not dynamic, or rotation supplies only an axis
            or only an angle.
        """
        grid = self.mesh.remesh(
            target_level=target_level,
            refinement_regions=refinement_regions,
            translation=translation,
            rotation_axis=rotation_axis,
            rotation_angle=rotation_angle,
            degrees=degrees,
            rotation_quaternion=rotation_quaternion,
            warn_outside_refinement=warn_outside_refinement,
        )
        transfer_simulation(self)
        return grid

    def molecular_viscosity(self, previous: CellField | None) -> CellField:
        """Evaluate the transport model on the current velocity.

        Parameters
        ----------
        previous : CellField or None
            Viscosity from the last evaluation, used by models that relax
            toward a new value. ``None`` on a fresh start.

        Returns
        -------
        CellField
            Molecular kinematic viscosity.
        """
        transport = self.config.simulator.flow_properties.transport
        velocity = self.fields[VELOCITY]
        temperature = None
        if isinstance(transport, ArrheniusFactor):
            temperature = self.fields.get(field_name(transport.field))
        return kinematic_viscosity(
            transport,
            velocity,
            gradient=self.scheme.fvc.grad(velocity)
            if transport.needs_rate
            else None,
            temperature=temperature,
            previous=previous,
        )

    def sync_models(self) -> None:
        """Expose updated model fields for user equations and VTK output."""
        if self.turbulence_state is not None:
            state = self.turbulence_state
            self.fields[NU] = state.nu
            self.fields.update(state.transported)
            for name, value in ((NUT, state.nut), (NU_EFF, state.nu_eff)):
                if value is not None:
                    self.fields[name] = value
        if self.radiation is not None:
            self.fields[INCIDENT_RADIATION] = self.radiation.G
            self.fluxes[QR] = self.radiation.qr

    @override
    def step(self, index: int, time: float, dt: float, dt0: float) -> RunState:
        """Archive user scalars once; flow drivers archive their own fields.

        Parameters
        ----------
        index : int
            Index stored on the completed step.
        time : float
            Time stored on the completed step.
        dt : float
            Width of this step, passed to the equations and the algorithm.
        dt0 : float
            Previous step width used to archive transient fields.

        Returns
        -------
        RunState
            Fields, fluxes and solve records after this step.
        """
        archive_equations(self, dt0)
        records: list[SolveRecord] = []
        solve_equations(self, EquationStage.BEFORE_MOMENTUM, dt, records)
        if self.algorithm is None:
            solve_equations(self, EquationStage.AFTER_PRESSURE, dt, records)
        else:
            records.extend(self._advance_flow(dt, dt0))
        solve_equations(self, EquationStage.AFTER_TURBULENCE, dt, records)
        converged = False
        simple = self.config.simulator.fv_solution.SIMPLE
        if simple is not None:
            converged = residuals_met(
                records,
                simple.residual_control,
                initial_residuals=self.initial_residuals,
            )
            if self.initial_residuals is None:
                self.initial_residuals = {
                    record.name: record.performance.initial_residual
                    for record in records
                }
        return RunState(
            index,
            time,
            dt,
            dict(self.fields),
            dict(self.fluxes),
            tuple(records),
            converged,
            self.pressure_name,
        )

    def _advance_flow(self, dt: float, dt0: float) -> tuple[SolveRecord, ...]:
        """Run the flow algorithm and store its state on this case."""
        assert self.algorithm is not None and self.turbulence_state is not None
        nu = self.molecular_viscosity(self.turbulence_state.nu)
        self.turbulence_state = replace(
            self.turbulence_state, nu=nu, nu_eff=None
        )
        flow = (VELOCITY, self.pressure_name)
        state = CouplingState(
            self.fields[VELOCITY],
            self.fields[self.pressure_name],
            self.fluxes[PHI],
            nu,
            turbulence_state=self.turbulence_state,
            fields={n: f for n, f in self.fields.items() if n not in flow},
            fluxes={n: f for n, f in self.fluxes.items() if n != PHI},
        )
        result = self.algorithm.step(
            state,
            StepTime(dt, dt0, self.fields.get(R_DELTA_T)),
            after_pressure=_AfterPressureEquations(self, dt),
        )
        self.store_coupling_state(result.state)
        self.turbulence_state = result.state.turbulence_state
        self.sync_models()
        return result.performances

    def store_coupling_state(self, state: CouplingState) -> None:
        """Copy the flow and every named field of ``state`` onto the case.

        Parameters
        ----------
        state : CouplingState
            Fields produced by the flow algorithm or one of its stages.
        """
        self.fields.update(state.fields)
        self.fluxes.update(state.fluxes)
        self.fields[VELOCITY] = state.velocity
        self.fields[self.pressure_name] = state.pressure
        self.fluxes[PHI] = state.phi
        radiation = self.radiation
        if radiation is not None:
            self.radiation = replace(
                radiation,
                G=state.fields.get(INCIDENT_RADIATION, radiation.G),
                qr=state.fluxes.get(QR, radiation.qr),
            )
