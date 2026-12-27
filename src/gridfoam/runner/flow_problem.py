"""Reusable flow problems with explicit initial fields and connected updates."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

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
from gridfoam.boundary.conditions.basic import ZeroGradientBC
from gridfoam.boundary.correct import correct_boundary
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
from gridfoam.meta.field_names import (
    PHI,
    PRESSURE,
    VELOCITY,
    FieldName,
    field_name,
)
from gridfoam.physics.flow.viscosity import kinematic_viscosity
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.post.forces.evaluator import ForceEvaluator, ForceResult
from gridfoam.runner._advance import FlowAdvance, StepResult
from gridfoam.runner._validation import CaseSource, read_config, validate_case
from gridfoam.runner.fields import create_fields, initialize_flow
from gridfoam.runner.mesh import CaseMesh
from gridfoam.runner.state import CaseState
from gridfoam.runner.time_control import step_context


@dataclass(frozen=True, eq=False)
class FlowParameters:
    """Physical inputs bound into one solve, distinct from the initial field.

    ``nu`` replaces the case's laminar kinematic viscosity with a uniform
    value of shape ``()``. ``dirichlet`` replaces values on configured
    ``fixedValue`` patches, keyed by field and exact patch name, as in
    :func:`~gridfoam.runner.fields.create_fields`: each value has the
    field's component shape or ``(patch_faces, *component_shape)``.
    Boundary types always come from the case. Tensors keep their
    autograd history; omitted entries keep the case values.
    """

    nu: Tensor | None = None
    dirichlet: Mapping[FieldName, Mapping[PatchName, Tensor]] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        frozen: dict[FieldName, Mapping[PatchName, Tensor]] = {}
        for name, patches in self.dirichlet.items():
            if not patches:
                raise ValueError(f"dirichlet entry for {name!r} has no patches")
            frozen[field_name(name)] = MappingProxyType(dict(patches))
        object.__setattr__(self, "dirichlet", MappingProxyType(frozen))

    def layout(self) -> FlowParameterLayout:
        """Positions of these parameters in a fixed-point tensor tuple."""
        return FlowParameterLayout(
            viscosity=self.nu is not None,
            dirichlet=tuple(
                (name, patch)
                for name in sorted(self.dirichlet)
                for patch in sorted(self.dirichlet[name], key=str)
            ),
        )

    def tensors(self) -> tuple[Tensor, ...]:
        """All parameter tensors, in the order of :meth:`layout`."""
        return self.layout().pack(self)


@dataclass(frozen=True)
class FlowParameterLayout:
    """Order of :class:`FlowParameters` entries in a ``TensorState``.

    A fixed-point adjoint differentiates a tuple of tensors; this layout
    names each position. ``viscosity`` comes first when present,
    followed by the ``(field, patch)`` Dirichlet values.
    """

    viscosity: bool = False
    dirichlet: tuple[tuple[FieldName, PatchName], ...] = ()

    def pack(self, parameters: FlowParameters) -> TensorState:
        """Flatten ``parameters``, which must match this layout exactly.

        Raises
        ------
        ValueError
            ``parameters`` has other entries than this layout.
        """
        if parameters.layout() != self:
            raise ValueError("parameters do not match the layout")
        values = [] if parameters.nu is None else [parameters.nu]
        values += [
            parameters.dirichlet[name][patch] for name, patch in self.dirichlet
        ]
        return tuple(values)

    def unpack(self, values: TensorState) -> FlowParameters:
        """Name the tensors of ``values`` by this layout.

        Raises
        ------
        ValueError
            The number of tensors differs from the layout.
        """
        if len(values) != int(self.viscosity) + len(self.dirichlet):
            raise ValueError("parameter count does not match the layout")
        nu = values[0] if self.viscosity else None
        rest = values[int(self.viscosity) :]
        dirichlet: dict[FieldName, dict[PatchName, Tensor]] = {}
        for (name, patch), value in zip(self.dirichlet, rest, strict=True):
            dirichlet.setdefault(name, {})[patch] = value
        return FlowParameters(nu, dirichlet)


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
            nu_eff = self._viscosity(flow.velocity, parameters.nu)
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
        cell_field = self._case_field(field)
        assert cell_field.boundary is not None
        conditions = cell_field.boundary.patches
        return tuple(
            sorted(
                (
                    patch
                    for patch, sides in self.grid.patches.items()
                    if conditions[patch].binds_value
                    and any(side.num_faces > 0 for side in sides)
                ),
                key=str,
            )
        )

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
        cell_field = self._case_field(field)
        allowed = self.fixed_value_patches(field)
        self._check_cell_layout(f"{field} cell values", values, cell_field)
        if not values.is_floating_point():
            raise ValueError(f"{field} cell values must be floating")
        result: dict[PatchName, Tensor] = {}
        for patch in allowed if patches is None else patches:
            if patch not in allowed:
                raise ValueError(
                    f"{field}: {patch!r} is not a fixedValue patch with faces"
                )
            sides = [
                side for side in self.grid.patches[patch] if side.num_faces
            ]
            if len(sides) != 1:
                raise ValueError(
                    f"{field}: {patch!r} has faces on {len(sides)} boundary "
                    "sides; cell gathering needs exactly one"
                )
            gathered = values[sides[0].adj_cells].to(dtype=self.grid.dtype)
            if not torch.isfinite(gathered).all():
                raise ValueError(
                    f"{field}: cells adjacent to {patch!r} must be finite"
                )
            result[patch] = gathered
        return result

    def _case_field(self, field: str) -> CellField:
        conditions = self._config.simulator.conditions
        if field not in conditions:
            raise ValueError(f"unknown case field {field!r}")
        with torch.no_grad():
            return create_fields(self.grid, conditions)[field_name(field)]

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
        velocity, pressure, phi, viscosity = self._initialize(
            initial, parameters
        )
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
            {VELOCITY: velocity, PRESSURE: pressure},
            {PHI: phi},
            TurbulenceState(viscosity),
        )
        report = None
        records: SolveRecords = ()
        previous = (
            FlowState(velocity, pressure, phi).tensors()
            if convergence is not None
            else ()
        )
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

    def _initialize(
        self,
        initial: tuple[Tensor | None, Tensor | None],
        parameters: FlowParameters,
    ) -> tuple[CellField, CellField, FaceField, CellField]:
        sim = self._config.simulator
        self._check_parameters(parameters)
        fields = create_fields(
            self.grid, sim.conditions, dirichlet=parameters.dirichlet
        )
        velocity, pressure = initial
        for name, label, data in (
            (VELOCITY, "initial_velocity", velocity),
            (PRESSURE, "initial_pressure", pressure),
        ):
            if data is not None:
                fields[name] = fields[name].with_data(
                    self._initial_data(label, data, fields[name])
                )
        fields, phi = initialize_flow(fields, PRESSURE)
        viscosity = self._viscosity(fields[VELOCITY], parameters.nu)
        return fields[VELOCITY], fields[PRESSURE], phi, viscosity

    def _check_cell_layout(
        self, label: str, data: Tensor, field: CellField
    ) -> None:
        shape = (self.grid.num_cells, *field.component_shape)
        if data.shape != shape:
            raise ValueError(f"{label} must have shape {shape}")
        if data.device != self.grid.device:
            raise ValueError(f"{label} must be on the grid device")

    def _initial_data(
        self, label: str, data: Tensor, field: CellField
    ) -> Tensor:
        self._check_cell_layout(label, data, field)
        if not data.is_floating_point() or not torch.isfinite(data).all():
            raise ValueError(f"{label} requires finite floating values")
        return data.to(dtype=self.grid.dtype).clone()

    def _viscosity(self, velocity: CellField, nu: Tensor | None) -> CellField:
        viscosity = kinematic_viscosity(
            self._config.simulator.flow_properties.transport, velocity
        )
        if nu is not None:
            scalar = nu.to(dtype=self.grid.dtype)
            viscosity = viscosity.with_data(
                scalar.expand(viscosity.data.shape).clone()
            )
        return correct_boundary(
            viscosity.with_boundary_conditions(
                {patch: ZeroGradientBC() for patch in self.grid.patches}
            )
        )

    def _check_parameters(self, parameters: FlowParameters) -> None:
        tensors = parameters.tensors()
        if any(value.device != self.grid.device for value in tensors):
            raise ValueError("parameters must be on the grid device")
        nu = parameters.nu
        if nu is None:
            return
        if nu.shape != () or not nu.is_floating_point():
            raise ValueError("nu must be a floating scalar tensor")
        if not math.isfinite(float(nu.detach())) or float(nu.detach()) <= 0:
            raise ValueError("nu must be finite and positive")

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
        guess = tuple(
            None if value is None else value.detach()
            for value in (initial_velocity, initial_pressure)
        )

        def setup(parameters: TensorState) -> SimpleInputs:
            velocity, pressure, phi, viscosity = self._initialize(
                (guess[0], guess[1]), names.unpack(parameters)
            )
            algorithm = Simple.from_config(
                SolverContext(self.scheme, self.solution), simple
            )
            return SimpleInputs(
                algorithm, FlowState(velocity, pressure, phi), viscosity
            )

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
