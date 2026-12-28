"""Advance prepared fields through flow and user-equation stages.

One :meth:`Simulation.step` passes a :class:`SimulationState` from stage to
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

from gridfoam.algorithm.interfaces import IFlowAlgorithm
from gridfoam.algorithm.result import residuals_met
from gridfoam.algorithm.state import StepTime
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.equation.context import TimeHistory
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.linalg.performance import SolveRecords
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.config.base import Float3
from gridfoam.meta.enums import ApplicationType
from gridfoam.meta.field_names import NU, PRESSURE, FieldName
from gridfoam.physics.flow.viscosity import viscosity_from_fields
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.runner._advance import CaseAdvance, FlowAdvance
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
from gridfoam.runner.state import SimulationState, StepResult
from gridfoam.runner.time_control import step_context


@final
@dataclass
class Simulation(ICase):
    """Control the fields, mesh and numerical updates of one simulation.

    Use :meth:`Runner.prepare` to create a simulation ready for its first
    step. Each :meth:`step` updates ``state`` and returns a :class:`StepResult`.
    The runner manages the clock, diagnostics and output. If you call
    ``step`` directly, your loop manages these tasks.

    Attributes
    ----------
    config : GridfoamConfig
        Validated case settings.
    mesh : IMeshBuilder
        Owner of the current grid.
    state : SimulationState
        Current fields, fluxes, model state and Crank-Nicolson histories.
    scheme : IDiscretization
        ``fvSchemes`` lookup.
    solution : ISolverProvider
        Linear solvers and relaxation factors.
    algorithm : IFlowAlgorithm or None
        Pressure–velocity driver, or ``None`` for an equations-only case.
        Remeshing rebuilds the driver. Supply ``algorithm_factory`` to
        keep a custom implementation across grid changes.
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
    state: SimulationState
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
            SimulationState(
                override_boundaries(fields, overrides), history=history
            ),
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

        Requires ``fluxel.motion: dynamic``. Each new cell takes values
        from the nearest old cell. The simulation rebuilds boundary
        conditions, ``phi``, wall distances and model coefficients.
        Histories and steady convergence restart at the current time
        and step number.

        Parameters
        ----------
        target_level : int, optional
            Surface refinement level before uniform subdivision.
        refinement_regions : list of (Float3, Float3, int), optional
            Replacement ``(min, max, level)`` boxes. An empty list
            clears the regions. Omit to keep the current boxes.
        translation : Float3, optional
            Absolute displacement from the original surface position.
        rotation_axis : fluxel.Axis or Float3, optional
            Axis of a rigid rotation, used with ``rotation_angle`` unless
            a quaternion is given.
        rotation_angle : float, optional
            Rotation magnitude about ``rotation_axis``.
        degrees : bool, optional
            Interpret ``rotation_angle`` in degrees instead of radians.
        rotation_quaternion : sequence of float, optional
            Absolute unit quaternion ``[w, x, y, z]``. Takes precedence
            over an axis-angle pair.
        warn_outside_refinement : bool, optional
            Warn if the surface intersects cells below ``target_level``.

        Returns
        -------
        IGrid
            Grid after remesh and field transfer, ready for the next step.

        Raises
        ------
        ValueError
            The mesh is static, the axis-angle pair is incomplete, or a
            fixed-value array depends on the old face order.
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
        """Evaluate the transport model on the current fields.

        Parameters
        ----------
        fields : mapping of FieldName to CellField
            Cell fields available to the transport model.
        previous : CellField or None
            Viscosity from the last evaluation, used by models that relax
            toward a new value. ``None`` on a fresh start.

        Returns
        -------
        CellField
            Molecular kinematic viscosity.
        """
        return viscosity_from_fields(
            self.config.simulator.flow_properties.transport,
            fields,
            gradient=self.scheme.fvc.grad,
            previous=previous,
        )

    def _update_transport(
        self, fields: Mapping[FieldName, CellField], model: TurbulenceState
    ) -> TurbulenceState:
        """Refresh transport after scalar updates and invalidate stale nuEff."""
        nu = self.molecular_viscosity(fields, model.nu)
        return replace(model, nu=nu, nu_eff=None)

    @override
    def step(
        self, index: int, time: float, dt: float, dt0: float
    ) -> StepResult:
        """Advance the simulation once and store the state for the next step.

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
        StepResult
            Fields, fluxes and solve records before post-processing.
            :meth:`Runner.iterate` adds diagnostics to the returned result.
        """
        with step_context(index, time, dt):
            result = self._stepper().advance(self.state, StepTime(dt, dt0))
            converged = self._check_convergence(result.records)
            self.state = result.state
            return StepResult(
                index,
                time,
                dt,
                result.state.fields,
                result.state.fluxes,
                result.records,
                converged,
                self.pressure_name,
                grid_id=self.mesh.grid_id,
            )

    def _stepper(self) -> CaseAdvance:
        """Bind the algorithm and equations of the current mesh snapshot."""
        flow = None
        if self.algorithm is not None:
            flow = FlowAdvance(
                self.algorithm, self.pressure_name, self._update_transport
            )
        return CaseAdvance(self.user_equations, flow)

    def _check_convergence(self, records: SolveRecords) -> bool:
        simple = self.config.simulator.fv_solution.SIMPLE
        if simple is None:
            return False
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
        return converged


type AlgorithmFactory = Callable[[Simulation], IFlowAlgorithm]
"""Build the flow algorithm of an initialized case.

It receives the case on its current grid, with the configured algorithm
in ``algorithm``, and returns the algorithm to run instead.
"""
