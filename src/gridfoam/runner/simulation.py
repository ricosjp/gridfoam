"""Advance prepared fields through flow and user-equation stages.

One :meth:`Simulation.step` passes a :class:`CaseState` from stage to
stage and stores the result once::

    UserEquations.archive           transient user scalars
    UserEquations.solve             beforeMomentum
    IFlowAlgorithm.step             afterPressure equations run in its hook
    UserEquations.solve             afterTurbulence
    residual control                SIMPLE only
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import final, override

import fluxel

from gridfoam.algorithm import (
    CouplingState,
    IAfterPressureCorrection,
    IFlowAlgorithm,
    StepTime,
)
from gridfoam.algorithm.result import StageResult, residuals_met
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.equation.context import TimeHistory
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.performance import SolveRecords
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.config.base import Float3
from gridfoam.meta.config.property import ArrheniusTransportConfig
from gridfoam.meta.enums import EquationStage
from gridfoam.meta.field_names import (
    PRESSURE,
    VELOCITY,
    FieldName,
    field_name,
)
from gridfoam.physics.flow.viscosity import kinematic_viscosity
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.runner._equations import R_DELTA_T, UserEquations
from gridfoam.runner._remesh import transfer_simulation
from gridfoam.runner.interfaces import ICase, IMeshBuilder
from gridfoam.runner.physics_modules import IPhysicsModule, select_modules
from gridfoam.runner.state import CaseState, RunState, model_fields


@final
class _AfterPressureEquations(IAfterPressureCorrection):
    """User equations configured to run after a pressure correction.

    Parameters
    ----------
    equations : UserEquations
        The case's scalar equations.
    base : CaseState
        State before the flow algorithm, supplying the fields the
        coupling state does not carry.
    pressure_name : FieldName
        Solved pressure, ``p`` or ``p_rgh``.
    dt : float
        Width of this step.
    """

    def __init__(
        self,
        equations: UserEquations,
        base: CaseState,
        pressure_name: FieldName,
        dt: float,
    ) -> None:
        self.equations = equations
        self.base = base
        self.pressure_name = pressure_name
        self.dt = dt

    @override
    def __call__(self, state: CouplingState) -> StageResult:
        """Solve the equations on the corrected flow and return them."""
        view = self.base.with_coupling(state, self.pressure_name)
        stage = EquationStage.AFTER_PRESSURE
        solved, records = self.equations.solve(view, stage, self.dt)
        unknowns = self.equations.unknowns(stage)
        return StageResult(
            state.with_fields({name: solved.fields[name] for name in unknowns}),
            records,
        )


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
    modules : tuple of IPhysicsModule
        Physical models the case enables, in initialisation order.
    history : TimeHistory
        Crank-Nicolson histories of the flow, model and user unknowns.
        Replaced, never mutated, each step.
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
    modules: tuple[IPhysicsModule, ...] = ()
    history: TimeHistory = field(default_factory=TimeHistory)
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
        modules = select_modules(config)
        return cls(
            config,
            mesh,
            fields,
            FvDiscretization(sim.fv_schemes),
            SolverProvider(sim.fv_solution),
            modules=modules,
            history=TimeHistory.fresh(
                name for module in modules for name in module.memory_fields()
            ),
        )

    @property
    def steady(self) -> bool:
        """Whether ``fvSolution`` selects steady SIMPLE iterations."""
        return self.config.simulator.fv_solution.steady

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

    @property
    def state(self) -> CaseState:
        """Fields, fluxes, model state and histories of the case now."""
        return CaseState(
            self.fields, self.fluxes, self.turbulence_state, self.history
        )

    @property
    def user_equations(self) -> UserEquations:
        """The configured scalar transport equations of the case."""
        return UserEquations(
            self.config.simulator.equations,
            self.scheme,
            self.solution,
            steady=self.steady,
        )

    def molecular_viscosity(
        self, fields: Mapping[FieldName, CellField], previous: CellField | None
    ) -> CellField:
        """Evaluate the transport model on the velocity of ``fields``.

        Parameters
        ----------
        fields : mapping of FieldName to CellField
            Cell fields holding the velocity and, for Arrhenius, the
            temperature.
        previous : CellField or None
            Viscosity from the last evaluation, used by models that relax
            toward a new value. ``None`` on a fresh start.

        Returns
        -------
        CellField
            Molecular kinematic viscosity.
        """
        transport = self.config.simulator.flow_properties.transport
        velocity = fields[VELOCITY]
        temperature = None
        if isinstance(transport, ArrheniusTransportConfig):
            temperature = fields.get(field_name(transport.arrhenius.field))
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
        self.fields.update(model_fields(self.turbulence_state))

    @override
    def step(self, index: int, time: float, dt: float, dt0: float) -> RunState:
        """Pass the case state through every stage, then store it once.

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
        equations = self.user_equations
        state = equations.archive(self.state, dt0)
        state, records = equations.solve(
            state, EquationStage.BEFORE_MOMENTUM, dt
        )
        if self.algorithm is None:
            state, solved = equations.solve(
                state, EquationStage.AFTER_PRESSURE, dt
            )
        else:
            state, solved = self._advance_flow(state, equations, dt, dt0)
        records += solved
        state, solved = equations.solve(
            state, EquationStage.AFTER_TURBULENCE, dt
        )
        records += solved
        self._store(state)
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
            records,
            converged,
            self.pressure_name,
        )

    def _advance_flow(
        self,
        state: CaseState,
        equations: UserEquations,
        dt: float,
        dt0: float,
    ) -> tuple[CaseState, SolveRecords]:
        """Run the flow algorithm on ``state`` and return its result."""
        assert self.algorithm is not None and state.turbulence_state is not None
        nu = self.molecular_viscosity(state.fields, state.turbulence_state.nu)
        turbulence = replace(state.turbulence_state, nu=nu, nu_eff=None)
        name = self.pressure_name
        result = self.algorithm.step(
            state.coupling(name, turbulence),
            StepTime(dt, dt0, state.fields.get(R_DELTA_T)),
            after_pressure=_AfterPressureEquations(equations, state, name, dt),
        )
        return state.with_coupling(result.state, name).with_models(), (
            result.records
        )

    def _store(self, state: CaseState) -> None:
        """Make ``state`` the current state of the case."""
        self.fields = dict(state.fields)
        self.fluxes = dict(state.fluxes)
        self.turbulence_state = state.turbulence_state
        self.history = state.history
