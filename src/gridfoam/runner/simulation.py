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

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import final, override

import fluxel

from gridfoam.algorithm.interfaces import (
    IAfterPressureCorrection,
    IFlowAlgorithm,
)
from gridfoam.algorithm.result import StageResult, residuals_met
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.equation.context import SolvePass, TimeHistory
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.linalg.performance import SolveRecords
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.config.base import Float3
from gridfoam.meta.config.property import ArrheniusTransportConfig
from gridfoam.meta.enums import ApplicationType, EquationStage
from gridfoam.meta.field_names import (
    NU,
    PRESSURE,
    R_DELTA_T,
    VELOCITY,
    FieldName,
    field_name,
)
from gridfoam.physics.flow.viscosity import kinematic_viscosity
from gridfoam.runner._equations import UserEquations
from gridfoam.runner._initialize import rebuild_models
from gridfoam.runner._remesh import (
    check_remesh_inputs,
    resolve_rotation,
    transfer_state,
)
from gridfoam.runner._validation import validate_modules
from gridfoam.runner.fields import BoundaryOverrides, override_boundaries
from gridfoam.runner.interfaces import ICase, IMeshBuilder, RemeshRequest
from gridfoam.runner.physics_modules.interfaces import IPhysicsModule
from gridfoam.runner.physics_modules.selection import select_modules
from gridfoam.runner.state import CaseState, RunState
from gridfoam.runner.time_control import step_context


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
    def apply(self, state: CouplingState, solve_pass: SolvePass) -> StageResult:
        """Solve the equations on the corrected flow and return them."""
        view = self.base.with_coupling(state, self.pressure_name)
        stage = EquationStage.AFTER_PRESSURE
        solved, records = self.equations.solve(view, stage, self.dt, solve_pass)
        unknowns = self.equations.unknowns(stage)
        return StageResult(
            state.with_fields({name: solved.fields[name] for name in unknowns}),
            records,
        )


@final
@dataclass
class Simulation(ICase):
    """Case dependencies and the current state, owned by one run.

    Build with :meth:`create`; ``start_models`` then returns the case
    with its flux, models and ``algorithm``. ``state`` is the only value
    that changes between steps, and each step or remesh replaces it once.
    A remesh rebuilds ``algorithm`` on the new grid, through
    ``algorithm_factory`` when set; an algorithm assigned directly does
    not survive it.

    Attributes
    ----------
    config : GridfoamConfig
        Validated case settings.
    mesh : IMeshBuilder
        Owner of the current grid.
    state : CaseState
        Current fields, fluxes, model state and Crank-Nicolson histories.
    scheme : IDiscretization
        ``fvSchemes`` lookup.
    solution : ISolverProvider
        Linear solvers and relaxation factors.
    algorithm : IFlowAlgorithm or None
        Pressure–velocity driver; ``None`` for an equations-only case.
    modules : tuple of IPhysicsModule
        Physical models the case enables, in initialization order.
    algorithm_factory : AlgorithmFactory or None
        Builds ``algorithm`` in place of the configured one, at startup
        and after every remesh.
    boundary_conditions : BoundaryOverrides
        Patch conditions that replace configured ones, at startup and
        after every remesh.
    pressure_name : FieldName
        Solved pressure, ``p`` or ``p_rgh``.
    initial_residuals : dict of str to float or None
        First-iteration residuals for SIMPLE relative control.
    """

    config: GridfoamConfig
    mesh: IMeshBuilder
    state: CaseState
    scheme: IDiscretization
    solution: ISolverProvider
    algorithm: IFlowAlgorithm | None = None
    modules: tuple[IPhysicsModule, ...] = ()
    algorithm_factory: AlgorithmFactory | None = None
    boundary_conditions: BoundaryOverrides = field(default_factory=dict)
    pressure_name: FieldName = PRESSURE
    initial_residuals: dict[str, float] | None = None

    @classmethod
    def create(
        cls,
        config: GridfoamConfig,
        mesh: IMeshBuilder,
        fields: dict[FieldName, CellField],
        *,
        scheme: IDiscretization | None = None,
        solution: ISolverProvider | None = None,
        modules: Sequence[IPhysicsModule] = (),
        algorithm_factory: AlgorithmFactory | None = None,
        boundary_conditions: BoundaryOverrides | None = None,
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
        scheme : IDiscretization, optional
            ``fvSchemes`` lookup replacing the configured one, for
            example with user operators.
        solution : ISolverProvider, optional
            Linear solvers replacing the configured ones, for example
            with a user solver factory.
        modules : sequence of IPhysicsModule, optional
            User modules run after the configured ones. Their
            :meth:`~IPhysicsModule.fields` are checked against
            ``config``, and fields marked ``memory`` get histories.
        algorithm_factory : AlgorithmFactory, optional
            Builds the flow algorithm in place of the configured one,
            again after every remesh.
        boundary_conditions : BoundaryOverrides, optional
            Patch conditions replacing configured ones on ``fields``,
            again after every remesh.

        Returns
        -------
        Simulation
            Case whose models are not assembled yet.

        Raises
        ------
        ValueError
            A user module's field or solver requirement is not met, an
            equations-only case is given an algorithm factory, or
            ``boundary_conditions`` names an unknown field or patch.
        """
        sim = config.simulator
        if (
            algorithm_factory is not None
            and sim.application is ApplicationType.EQUATIONS
        ):
            raise ValueError("an equations-only case has no flow algorithm")
        if scheme is None:
            scheme = FvDiscretization(sim.fv_schemes)
        selected = (*select_modules(config), *modules)
        validate_modules(config, scheme, selected, solution=solution)
        if solution is None:
            solution = SolverProvider(sim.fv_solution)
        overrides = dict(boundary_conditions or {})
        history = TimeHistory.fresh(
            name
            for module in selected
            for name, requirement in module.fields().items()
            if requirement.memory
        )
        return cls(
            config,
            mesh,
            CaseState(override_boundaries(fields, overrides), history=history),
            scheme,
            solution,
            modules=selected,
            algorithm_factory=algorithm_factory,
            boundary_conditions=overrides,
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
        check_remesh_inputs(self.fields)
        request = RemeshRequest(
            target_level=target_level,
            refinement_regions=(
                None
                if refinement_regions is None
                else tuple(refinement_regions)
            ),
            translation=translation,
            rotation_quaternion=resolve_rotation(
                rotation_axis,
                rotation_angle,
                rotation_quaternion,
                degrees=degrees,
            ),
            warn_outside_refinement=warn_outside_refinement,
        )
        candidate = self.mesh.remeshed(request)
        transferred = transfer_state(
            self.state,
            candidate.grid,
            self.config.simulator.conditions,
            self.boundary_conditions,
        )
        rebuilt = rebuild_models(
            replace(
                self,
                mesh=candidate,
                state=transferred,
                algorithm=None,
                initial_residuals=None,
            ),
            previous_nu=transferred.fields.get(NU),
        )
        # Publish only grid-bound state, after every fallible operation.
        self.mesh = rebuilt.mesh
        self.state = rebuilt.state
        self.algorithm = rebuilt.algorithm
        self.pressure_name = rebuilt.pressure_name
        self.initial_residuals = rebuilt.initial_residuals
        return self.mesh.grid

    @property
    @override
    def fields(self) -> Mapping[FieldName, CellField]:
        """Current cell fields, read-only."""
        return self.state.fields

    @property
    @override
    def fluxes(self) -> Mapping[FieldName, FaceField]:
        """Current face fluxes, read-only."""
        return self.state.fluxes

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
        with step_context(index, time, dt):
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
            self.state = state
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
                state.fields,
                state.fluxes,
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


type AlgorithmFactory = Callable[[Simulation], IFlowAlgorithm]
"""Build the flow algorithm of an initialized case.

It receives the case on its current grid, with the configured algorithm
in ``algorithm``, and returns the algorithm to run instead.
"""
