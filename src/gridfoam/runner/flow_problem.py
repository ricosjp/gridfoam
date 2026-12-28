"""Reusable flow problems with explicit initial fields and connected updates."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from gridfoam.adjoint.fixed_point import FixedPointAdjoint
from gridfoam.adjoint.flow_state import FlowState
from gridfoam.adjoint.result import (
    AdjointDiagnostics,
    IterationControl,
    IterationReport,
)
from gridfoam.adjoint.simple import SimpleInputs, SimpleProblem
from gridfoam.adjoint.state import TensorState
from gridfoam.algorithm.factory import make_flow_algorithm
from gridfoam.algorithm.simple import Simple
from gridfoam.algorithm.state import StepTime
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.equation.context import SolverContext
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.linalg.performance import SolveRecords
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import GridfoamConfig, SimulatorConfig
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.config.property import (
    NewtonianTransportConfig,
    StokesTurbulence,
)
from gridfoam.meta.enums import (
    ApplicationType,
    DdtScheme,
    MeshMotion,
)
from gridfoam.meta.field_names import PHI, PRESSURE, VELOCITY
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.post.forces.evaluator import ForceEvaluator, ForceResult
from gridfoam.runner._advance import FlowAdvance, StepResult
from gridfoam.runner._flow_inputs import (
    FlowInputs,
    FlowParameterLayout,
    FlowParameters,
)
from gridfoam.runner._validation import CaseSource, read_config, validate_case
from gridfoam.runner.mesh import CaseMesh
from gridfoam.runner.state import CaseState
from gridfoam.runner.time_control import step_context

__all__ = [
    "FlowConvergenceError",
    "FlowParameterLayout",
    "FlowParameters",
    "FlowProblem",
    "FlowResult",
    "prepare_flow_problem",
]


@dataclass(frozen=True)
class FlowResult:
    """Final fields, optional forces and execution diagnostics.

    Fields retain their graphs and time histories. ``iterations`` counts
    SIMPLE updates or PISO/PIMPLE time steps, not inner correctors.
    ``convergence`` is present for a convergence-controlled solve and a
    fixed-point solve. ``adjoint`` is present only for a fixed-point
    solve; its ``backward`` report is filled by each backward call.
    ``records`` are the linear solves of the last recorded update and
    are empty for a fixed-point solve, whose forward records no graph.
    The result is an observation, not a complete transient restart API.
    """

    velocity: CellField
    pressure: CellField
    phi: FaceField
    nu_eff: CellField
    iterations: int
    time: float
    records: SolveRecords
    convergence: IterationReport | None = None
    forces: ForceResult | None = None
    adjoint: AdjointDiagnostics | None = None


class FlowConvergenceError(RuntimeError):
    """A SIMPLE trajectory reached its limit before meeting tolerance."""

    def __init__(self, report: IterationReport) -> None:
        self.report = report
        super().__init__(
            f"SIMPLE did not converge after {report.iterations} iterations "
            f"(scaled residual {report.scaled_residual:.6g}; required <= 1)"
        )


@dataclass(frozen=True)
class FlowProblem:
    """Fixed dependencies reused by independent differentiable flow solves.

    Construct with ``prepare_flow_problem``. Each solve creates fresh
    fields and an algorithm; no input, output, history or graph is cached.
    Initial velocity is a tensor in this grid's cell order, in L/T units.
    :class:`FlowParameters` bind viscosity and ``fixedValue`` boundary
    values the same way for :meth:`solve` (unrolled updates) and
    :meth:`solve_fixed_point` (stationary adjoint).
    """

    grid: IGrid
    scheme: IDiscretization
    solution: ISolverProvider
    _config: GridfoamConfig
    _forces: ForceEvaluator | None

    def solve(
        self,
        initial_velocity: Tensor | None = None,
        *,
        initial_pressure: Tensor | None = None,
        parameters: FlowParameters | None = None,
        steps: int | None = None,
        convergence: IterationControl | None = None,
        evaluate_forces: bool = False,
    ) -> FlowResult:
        """Differentiate the executed updates from the inputs to final fields.

        Specify exactly one of ``steps`` or ``convergence``. ``steps``
        performs exactly that many updates, including for an already
        steady field. ``convergence`` is SIMPLE-only and differentiates
        the updates executed before stopping, not the stopping decision.
        YAML endTime and residualControl do not stop this loop.

        ``initial_velocity`` has shape (cells, 3), on the grid device.
        Conversion to the grid dtype preserves its gradient. If omitted,
        use the case's initial U. ``initial_pressure`` (cells,) likewise
        replaces the case's initial p; its boundary values are then
        evaluated from it. Boundary correction and initial flux
        construction remain in the graph.
        Inputs are not modified. Viscosity and ``fixedValue`` boundary
        values come from the case unless ``parameters`` replace them;
        gradients reach both the initial velocity and the parameters.

        PISO/PIMPLE start at time zero with fixed deltaT and Euler history.
        ``evaluate_forces`` requires forceCoeff and evaluates the final
        fields with the same viscosity. No fields, CSV or VTK are written.
        The caller's no_grad/inference context is respected.

        Parameters
        ----------
        initial_velocity : Tensor, optional
            Cell velocity ``(cells, 3)`` on the grid device, or the case
            initial ``U`` when omitted.
        initial_pressure : Tensor, optional
            Cell pressure ``(cells,)`` on the grid device, or the case
            initial ``p`` when omitted.
        parameters : FlowParameters, optional
            Viscosity and ``fixedValue`` boundary values replacing the
            case values.
        steps : int, optional
            Exact number of updates to differentiate, including a field
            that is already steady.
        convergence : IterationControl, optional
            SIMPLE stopping rule for the updates that were executed.
        evaluate_forces : bool, optional
            Evaluate the final forces when forceCoeff is configured.

        Returns
        -------
        FlowResult
            Final fields, optional forces and execution diagnostics.

        Raises
        ------
        ValueError
            Stopping is not one valid ``steps`` or SIMPLE convergence
            choice, forces lack forceCoeff, an initial field is not a
            finite tensor of its cell shape on the grid device, or
            ``parameters`` are invalid for this case.
        """
        limit = self._iteration_limit(steps, convergence)
        evaluator = self._force_evaluator(evaluate_forces)
        # Lazy geometry caches created by an evaluation must remain usable
        # in a later training call. Keep the caller's gradient policy.
        grad_enabled = torch.is_grad_enabled()
        with torch.inference_mode(False), torch.set_grad_enabled(grad_enabled):
            return self._solve(
                (initial_velocity, initial_pressure),
                parameters or FlowParameters(),
                limit,
                convergence,
                evaluator,
            )

    def solve_fixed_point(
        self,
        parameters: FlowParameters,
        *,
        initial_velocity: Tensor | None = None,
        initial_pressure: Tensor | None = None,
        forward: IterationControl | None = None,
        backward: IterationControl | None = None,
        evaluate_forces: bool = False,
    ) -> FlowResult:
        """Converge SIMPLE and differentiate the steady state by its adjoint.

        Forward iterates without recording a graph until ``forward`` is
        met; backward solves the fixed-point adjoint to ``backward`` with
        one replayed update (:class:`~gridfoam.adjoint.FixedPointAdjoint`).
        Gradients reach ``parameters`` only. ``initial_velocity`` and
        ``initial_pressure`` are only the starting guess: they are
        detached and get no gradient. Forces
        use the viscosity rebuilt from ``parameters``, so their direct
        dependence on ``nu`` is kept. The caller's no_grad/inference
        context is respected.

        Parameters
        ----------
        parameters : FlowParameters
            Viscosity and ``fixedValue`` boundary values to differentiate.
        initial_velocity : Tensor, optional
            Starting guess ``(cells, 3)`` on the grid device, or the case
            initial ``U`` when omitted.
        initial_pressure : Tensor, optional
            Starting guess ``(cells,)`` on the grid device, or the case
            initial ``p`` when omitted.
        forward : IterationControl, optional
            Stopping rule of the primal iteration.
        backward : IterationControl, optional
            Stopping rule of the adjoint iteration.
        evaluate_forces : bool, optional
            Evaluate the final forces when forceCoeff is configured.

        Returns
        -------
        FlowResult
            Converged fields, optional forces and the adjoint diagnostics.

        Raises
        ------
        ValueError
            The case is not SIMPLE, forces lack forceCoeff, or the
            initial fields or parameters are invalid.
        AdjointConvergenceError
            The primal or adjoint iteration does not converge.
        """
        evaluator = self._force_evaluator(evaluate_forces)
        layout = parameters.layout()
        values = layout.pack(parameters)
        problem = self.as_fixed_point(
            layout,
            initial_velocity=initial_velocity,
            initial_pressure=initial_pressure,
        )
        method = FixedPointAdjoint(forward=forward, backward=backward)
        grad_enabled = torch.is_grad_enabled()
        with torch.inference_mode(False), torch.set_grad_enabled(grad_enabled):
            result = method.solve(problem, values)
            # Only nu_eff needs a direct graph to parameters; state templates
            # are overwritten by result.state immediately below.
            with torch.no_grad():
                template = problem.setup(values).state
            flow = template.with_tensors(result.state)
            nu_eff = self._inputs.viscosity(flow.velocity, parameters.nu)
            report = result.diagnostics.forward
            forces = None
            if evaluator is not None:
                forces = evaluator.evaluate(
                    flow.pressure, flow.velocity, nu_eff, time=0.0
                )
        return FlowResult(
            flow.velocity,
            flow.pressure,
            flow.phi,
            nu_eff,
            report.iterations,
            0.0,
            (),
            report,
            forces,
            result.diagnostics,
        )

    def fixed_value_patches(self, field: str) -> tuple[PatchName, ...]:
        """Patches with faces whose ``fixedValue`` values can be replaced.

        Parameters
        ----------
        field : str
            Case field label, such as ``"U"`` or ``"p"``.

        Returns
        -------
        tuple of PatchName
            Patches in name order whose ``field`` condition binds a
            value, excluding patches without faces.

        Raises
        ------
        ValueError
            ``field`` is not a case field.
        """
        return self._inputs.fixed_value_patches(field)

    def dirichlet_from_cells(
        self,
        field: str,
        values: Tensor,
        patches: Sequence[PatchName] | None = None,
    ) -> dict[PatchName, Tensor]:
        """Gather per-face ``fixedValue`` values from patch-adjacent cells.

        Each face of a patch takes the value of its adjacent cell, so a
        cell-format input ``(cells, *component_shape)`` can feed
        :attr:`FlowParameters.dirichlet`. Only the gathered cells must be
        finite; other cells, for example NaN padding, are ignored and get
        zero gradient. A cell next to two patches gives both the same
        value. The gather keeps the autograd history of ``values``.

        Parameters
        ----------
        field : str
            Case field label, such as ``"U"`` or ``"p"``.
        values : Tensor
            Cell values ``(cells, *component_shape)`` on the grid device.
        patches : sequence of PatchName, optional
            Patches to gather; defaults to :meth:`fixed_value_patches`.

        Returns
        -------
        dict of PatchName to Tensor
            Per-face values ``(patch_faces, *component_shape)``.

        Raises
        ------
        ValueError
            ``values`` has the wrong shape, device or dtype, a patch is
            not a ``fixedValue`` patch with faces, its faces lie on more
            than one boundary side, or a gathered value is not finite.
        """
        return self._inputs.dirichlet_from_cells(field, values, patches)

    @property
    def _inputs(self) -> FlowInputs:
        sim = self._config.simulator
        return FlowInputs(
            self.grid, sim.conditions, sim.flow_properties.transport
        )

    def _iteration_limit(
        self, steps: int | None, convergence: IterationControl | None
    ) -> int:
        if (steps is None) == (convergence is None):
            raise ValueError("specify exactly one of steps or convergence")
        if steps is not None:
            if type(steps) is not int or steps < 1:
                raise ValueError("steps must be a positive integer")
            return steps
        assert convergence is not None
        if not self._config.simulator.fv_solution.steady:
            raise ValueError(
                "convergence stopping requires a steady algorithm (SIMPLE)"
            )
        return convergence.max_iterations

    def _force_evaluator(self, requested: bool) -> ForceEvaluator | None:
        if not requested:
            return None
        if self._forces is None:
            raise ValueError("evaluate_forces requires forceCoeff")
        return self._forces

    def _solve(
        self,
        initial: tuple[Tensor | None, Tensor | None],
        parameters: FlowParameters,
        limit: int,
        convergence: IterationControl | None,
        evaluator: ForceEvaluator | None,
    ) -> FlowResult:
        start, viscosity = self._inputs.bind(initial, parameters)
        algorithm = make_flow_algorithm(
            SolverContext(self.scheme, self.solution),
            self._config.simulator.fv_solution,
        )
        flow = FlowAdvance(algorithm)
        sim = self._config.simulator
        step_time = (
            StepTime.steady()
            if sim.fv_solution.steady
            else StepTime.transient(sim.control.delta_t)
        )
        state = CaseState(
            {VELOCITY: start.velocity, PRESSURE: start.pressure},
            {PHI: start.phi},
            TurbulenceState(viscosity),
        )
        report = None
        records: SolveRecords = ()
        previous = start.tensors() if convergence is not None else ()
        for iteration in range(1, limit + 1):
            with step_context(iteration):
                result = flow.advance(state, step_time)
            current = _checked_tensors(result, iteration)
            state, records = result.state, result.records
            if convergence is not None:
                report = convergence.check(previous, current, iteration)
                if report.converged:
                    break
                previous = current
        else:
            if report is not None:
                raise FlowConvergenceError(report)
        velocity, pressure = state.fields[VELOCITY], state.fields[PRESSURE]
        phi = state.fluxes[PHI]
        time = iteration * step_time.dt if step_time.dt is not None else 0.0
        forces = None
        if evaluator is not None:
            forces = evaluator.evaluate(
                pressure, velocity, viscosity, time=time
            )
        return FlowResult(
            velocity,
            pressure,
            phi,
            viscosity,
            iteration,
            time,
            records,
            report,
            forces,
        )

    def as_fixed_point(
        self,
        layout: FlowParameterLayout | None = None,
        *,
        initial_velocity: Tensor | None = None,
        initial_pressure: Tensor | None = None,
    ) -> SimpleProblem:
        """Adapt the same preparation for a stationary SIMPLE adjoint.

        The adapter's parameter tuple follows ``layout`` (no parameters
        when omitted) and is bound exactly as in :meth:`solve`.
        ``initial_velocity`` and ``initial_pressure`` are the starting
        guess of the primal iteration; a fixed-point adjoint gives them
        no gradient.
        :meth:`solve_fixed_point` wraps this adapter.

        Parameters
        ----------
        layout : FlowParameterLayout, optional
            Names of the tensors in the parameter tuple.
        initial_velocity : Tensor, optional
            Starting guess ``(cells, 3)``, or the case initial ``U``.
        initial_pressure : Tensor, optional
            Starting guess ``(cells,)``, or the case initial ``p``.

        Returns
        -------
        SimpleProblem
            Replayable SIMPLE problem on this grid.

        Raises
        ------
        ValueError
            The case is not SIMPLE.
        """
        simple = self._config.simulator.fv_solution.SIMPLE
        if simple is None:
            raise ValueError("fixed-point adjoints require SIMPLE")
        names = layout or FlowParameterLayout()
        guess = (
            None if initial_velocity is None else initial_velocity.detach(),
            None if initial_pressure is None else initial_pressure.detach(),
        )
        inputs = self._inputs

        def setup(parameters: TensorState) -> SimpleInputs:
            state, viscosity = inputs.bind(guess, names.unpack(parameters))
            algorithm = Simple.from_config(
                SolverContext(self.scheme, self.solution), simple
            )
            return SimpleInputs(algorithm, state, viscosity)

        return SimpleProblem(self.grid, setup)


@torch.inference_mode(False)
def _checked_tensors(result: StepResult, iteration: int) -> TensorState:
    """Pack diagnostics only. State restoration would discard old_time."""
    failed = [
        record.name
        for record in result.records
        if not record.performance.converged
    ]
    if failed:
        raise RuntimeError(
            f"linear solves did not converge at step {iteration}: {failed}"
        )
    state = result.state
    current = FlowState(
        state.fields[VELOCITY], state.fields[PRESSURE], state.fluxes[PHI]
    ).tensors()
    if not all(torch.isfinite(value).all() for value in current):
        raise FloatingPointError(f"nonfinite flow at step {iteration}")
    return current


@torch.no_grad()
def prepare_flow_problem(source: CaseSource) -> FlowProblem:
    """Prepare fixed-grid laminar flow once, keeping only its geometry.

    Supports SIMPLE and fixed-step Euler PISO/PIMPLE. Case settings are
    copied; paths retain the runner's cwd convention. Reprepare to change
    the mesh, dtype or device. No snapshots or reports are written.

    Parameters
    ----------
    source : str or Path or GridfoamConfig
        YAML path or an already loaded configuration.

    Returns
    -------
    FlowProblem
        Fixed-grid laminar problem.

    Raises
    ------
    ValueError
        ``validate_case`` rejects the case.
    """
    config = read_config(source).model_copy(deep=True)
    sim = config.simulator
    scheme = FvDiscretization(sim.fv_schemes)
    _validate_flow_case(config, scheme)
    validate_case(config, scheme)
    solution = SolverProvider(sim.fv_solution)
    grid = CaseMesh.from_config(config).grid
    force_config = (
        None if sim.post_processing is None else sim.post_processing.force_coeff
    )
    forces = (
        None
        if force_config is None
        else ForceEvaluator(grid, force_config, scheme)
    )
    return FlowProblem(grid, scheme, solution, config, forces)


def _validate_flow_case(
    config: GridfoamConfig, scheme: IDiscretization
) -> None:
    sim = config.simulator
    if sim.application is not ApplicationType.INCOMPRESSIBLE_FLOW:
        raise NotImplementedError("flow problems require incompressible flow")
    if config.fluxel.motion is not MeshMotion.STATIC:
        raise NotImplementedError("flow problems require a fixed static grid")
    _validate_flow_properties(sim)
    if sim.equations or sim.conditions.keys() - {VELOCITY, PRESSURE}:
        raise NotImplementedError("flow problems support only U and p")
    if sim.fv_solution.potential_flow is not None:
        raise NotImplementedError(
            "flow problems do not support potential-flow initialization"
        )
    if not sim.fv_solution.steady:
        _validate_transient_flow(sim, scheme)


def _validate_flow_properties(sim: SimulatorConfig) -> None:
    properties = sim.flow_properties
    if not isinstance(properties.turbulence, StokesTurbulence):
        raise NotImplementedError("flow problems require laminar Stokes flow")
    if not isinstance(properties.transport, NewtonianTransportConfig):
        raise NotImplementedError("flow problems require Newtonian transport")
    # The case schema requires Boussinesq transport for active radiation.
    if properties.boussinesq is not None:
        raise NotImplementedError("flow problems do not support heat/radiation")


def _validate_transient_flow(
    sim: SimulatorConfig, scheme: IDiscretization
) -> None:
    """Require a fixed step and corrector count for transient solves."""
    if scheme.ddt_scheme(VELOCITY).scheme is not DdtScheme.EULER:
        raise NotImplementedError("transient flow problems require Euler ddt")
    if sim.control.adjust_time_step:
        raise NotImplementedError(
            "transient flow problems require a fixed deltaT"
        )
    pimple = sim.fv_solution.PIMPLE
    if pimple is not None and pimple.residual_control:
        raise NotImplementedError(
            "transient flow problems require fixed PIMPLE correctors"
        )
