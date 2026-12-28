"""Reusable flow problems with explicit initial fields and connected updates."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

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
from gridfoam.runner._advance import AdvanceResult, FlowAdvance
from gridfoam.runner._flow_inputs import (
    FlowInputs,
    FlowParameterLayout,
    FlowParameters,
)
from gridfoam.runner._validation import CaseSource, read_config, validate_case
from gridfoam.runner.mesh import CaseMesh
from gridfoam.runner.state import SimulationState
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

    Fields retain their graphs and time histories. The result omits
    some of the state needed to restart a transient simulation.

    Attributes
    ----------
    velocity : CellField
        Final cell velocities.
    pressure : CellField
        Final cell pressures.
    phi : FaceField
        Final volume flux through each face.
    nu_eff : CellField
        Effective kinematic viscosity used by the flow.
    iterations : int
        Number of SIMPLE updates or PISO/PIMPLE time steps, excluding
        inner correctors.
    time : float
        Elapsed time for a transient solve, zero for SIMPLE.
    records : SolveRecords
        Linear solves of the last unrolled update. Empty in adjoint mode.
    convergence : IterationReport or None
        Forward convergence report. Absent for a fixed step count.
    forces : ForceResult or None
        Final forces when requested with ``evaluate_forces=True``.
    adjoint : AdjointDiagnostics or None
        Reports for adjoint mode. Each backward call updates ``backward``.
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
    """Run independent differentiable flow simulations on a fixed grid.

    Call :func:`prepare_flow_problem` once, then vary the initial fields or
    :class:`FlowParameters` in each call to :meth:`solve`. Each solve creates
    fresh fields and an algorithm. No solution, history or autograd graph
    carries over to the next call.

    Attributes
    ----------
    grid : IGrid
        Fixed cell and face ordering, geometry, device and floating-point dtype.
    scheme : IDiscretization
        Finite-volume operators selected by the case's ``fvSchemes``.
    solution : ISolverProvider
        Linear solvers and relaxation settings from ``fvSolution``.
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
        mode: Literal["unrolled", "adjoint"] = "unrolled",
        initial_pressure: Tensor | None = None,
        parameters: FlowParameters | None = None,
        steps: int | None = None,
        convergence: IterationControl | None = None,
        backward: IterationControl | None = None,
        evaluate_forces: bool = False,
    ) -> FlowResult:
        """Compute the flow after a sequence of updates or at steady state.

        The stopping rule comes from this call. YAML ``endTime`` and SIMPLE
        ``residualControl`` do not stop the solve. Transient runs start at time
        zero. Each call leaves its inputs unchanged, respects the caller's
        gradient recording mode and keeps all results in memory.

        Parameters
        ----------
        initial_velocity : Tensor, optional
            Initial cell velocities of shape ``[C, 3]`` in grid order, in units
            of length per time. Defaults to the case's ``U``.
        mode : {"unrolled", "adjoint"}, optional
            ``"unrolled"`` (default) differentiates the executed updates with
            respect to initial fields and parameters. Supply exactly one of
            ``steps`` or ``convergence``. The stopping decision is outside
            the graph.

            ``"adjoint"`` differentiates the converged SIMPLE solution with
            respect to parameters only. The initial fields are detached
            starting guesses. Omit ``steps``.
        initial_pressure : Tensor, optional
            Cell pressures of shape ``[C]``. Defaults to the initial ``p``.
            Both initial tensors must be finite floating-point values on the
            grid device. Conversion to the grid dtype preserves gradients.
        parameters : FlowParameters, optional
            Viscosity and prescribed patch values to override for this solve.
        steps : int, optional
            Positive number of SIMPLE iterations or PISO/PIMPLE time steps.
            Required for transient flow.
        convergence : IterationControl, optional
            Forward stopping rule for SIMPLE. Defaults to ``IterationControl()``
            in adjoint mode.
        backward : IterationControl, optional
            Stopping rule for the fixed-point adjoint. Only available in
            adjoint mode, where it defaults to ``IterationControl()``.
        evaluate_forces : bool, optional
            Compute forces on the final fields. Requires ``forceCoeff``.

        Returns
        -------
        FlowResult
            Final fields, optional forces and convergence diagnostics.

        Raises
        ------
        ValueError
            Invalid inputs or stopping rules, or missing force configuration.
        FlowConvergenceError
            The unrolled SIMPLE solve reached its iteration limit.
        AdjointConvergenceError
            The steady solve or its backward adjoint failed to converge.
        RuntimeError
            An unrolled step contains a failed linear solve, or a differentiated
            linear solve fails the implicit adjoint checks.
        FloatingPointError
            An unrolled step produces non-finite flow values or a convergence
            check encounters a non-finite residual.

        Notes
        -----
        The first-order adjoint replays one SIMPLE update during backward.
        Both flow modes use implicit differentiation for individual linear
        systems by default. See :doc:`/user_guide/differentiation` for solver
        tolerances and supported cases.

        Examples
        --------
        Compare two stopping rules on the same grid.

        >>> from gridfoam.runner import prepare_flow_problem
        >>> path = "examples/optimize/lid_velocity/case.yaml"
        >>> problem = prepare_flow_problem(path)
        >>> short = problem.solve(steps=10)
        >>> steady = problem.solve(mode="adjoint")
        >>> short.iterations, steady.convergence.converged
        (10, True)
        """
        initial = initial_velocity, initial_pressure
        parameters = parameters or FlowParameters()
        evaluator = self._force_evaluator(evaluate_forces)
        # Geometry cached during inference must work in later training calls.
        grad_enabled = torch.is_grad_enabled()
        with torch.inference_mode(False), torch.set_grad_enabled(grad_enabled):
            if mode == "unrolled":
                if backward is not None:
                    raise ValueError("backward requires mode='adjoint'")
                limit = self._iteration_limit(steps, convergence)
                result = self._solve_unrolled(
                    initial, parameters, limit, convergence
                )
            elif mode == "adjoint":
                if steps is not None:
                    raise ValueError("steps is only valid in mode='unrolled'")
                result = self._solve_fixed_point(
                    initial, parameters, convergence, backward
                )
            else:
                raise ValueError("mode must be 'unrolled' or 'adjoint'")
            if evaluator is None:
                return result
            forces = evaluator.evaluate(
                result.pressure,
                result.velocity,
                result.nu_eff,
                time=result.time,
            )
            return replace(result, forces=forces)

    def fixed_value_patches(self, field: str) -> tuple[PatchName, ...]:
        """List the mesh patches that accept prescribed values for a field.

        Parameters
        ----------
        field : str
            Case field label, such as ``"U"`` or ``"p"``.

        Returns
        -------
        tuple of PatchName
            Nonempty patches in name order. Use these names as keys in
            ``FlowParameters.dirichlet[field]``.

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
            Patches to gather. Defaults to :meth:`fixed_value_patches`.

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

    def _solve_unrolled(
        self,
        initial: tuple[Tensor | None, Tensor | None],
        parameters: FlowParameters,
        limit: int,
        convergence: IterationControl | None,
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
        state = SimulationState(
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
        return FlowResult(
            velocity,
            pressure,
            phi,
            viscosity,
            iteration,
            time,
            records,
            report,
        )

    def _solve_fixed_point(
        self,
        initial: tuple[Tensor | None, Tensor | None],
        parameters: FlowParameters,
        convergence: IterationControl | None,
        backward: IterationControl | None,
    ) -> FlowResult:
        layout = parameters.layout()
        values = layout.pack(parameters)
        velocity, pressure = initial
        problem = self.as_fixed_point(
            layout, initial_velocity=velocity, initial_pressure=pressure
        )
        method = FixedPointAdjoint(forward=convergence, backward=backward)
        result = method.solve(problem, values)
        # The converged state replaces the template. Viscosity must retain
        # its direct dependence on nu for force gradients.
        with torch.no_grad():
            template = problem.setup(values).state
        flow = template.with_tensors(result.state)
        nu_eff = self._inputs.viscosity(flow.velocity, parameters.nu)
        report = result.diagnostics.forward
        return FlowResult(
            flow.velocity,
            flow.pressure,
            flow.phi,
            nu_eff,
            report.iterations,
            0.0,
            (),
            report,
            adjoint=result.diagnostics,
        )

    def as_fixed_point(
        self,
        layout: FlowParameterLayout | None = None,
        *,
        initial_velocity: Tensor | None = None,
        initial_pressure: Tensor | None = None,
    ) -> SimpleProblem:
        """Expose one repeatable SIMPLE update for a custom adjoint method.

        For the built-in method, call ``solve(mode="adjoint")`` directly.
        It builds this adapter and detaches the initial guesses. Use
        :meth:`FlowParameters.layout` to specify the order in which a
        custom method supplies the parameter tensors.

        Parameters
        ----------
        layout : FlowParameterLayout, optional
            Ordered parameter names. Omit for a problem with no parameters.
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
def _checked_tensors(result: AdvanceResult, iteration: int) -> TensorState:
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
    """Prepare a fixed-grid flow problem for repeated differentiable solves.

    Use a static mesh and incompressible, laminar Newtonian flow with only
    velocity ``U`` and pressure ``p``. SIMPLE supports both differentiation
    modes. PISO and PIMPLE require Euler time integration, a fixed time
    step and fixed corrector counts.

    Parameters
    ----------
    source : str or Path or GridfoamConfig
        YAML file or configuration to copy. Relative paths resolve from
        the working directory.

    Returns
    -------
    FlowProblem
        Reusable grid, discretization and solver settings. Prepare a new
        problem to change the mesh, dtype or device.

    Raises
    ------
    ValueError
        Case settings, fields or solver selections fail validation.
    NotImplementedError
        The case requires unsupported physics, a moving mesh, additional
        equations, potential-flow initialization or unsupported time controls.

    See Also
    --------
    FlowProblem.solve : Choose the stopping rule and differentiation mode.
    Runner.from_config : Run a case with scheduled output.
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
