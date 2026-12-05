"""Reusable flow problems with explicit initial fields and connected updates."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from gridfoam.adjoint import (
    FlowState,
    IterationControl,
    IterationReport,
    SimpleInputs,
    SimpleProblem,
    TensorState,
)
from gridfoam.algorithm import (
    CouplingState,
    IFlowAlgorithm,
    StepTime,
    make_flow_algorithm,
)
from gridfoam.boundary.conditions.basic import ZeroGradientBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.equation.context import SolverContext
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.performance import Performances
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.config.property import (
    NewtonianTransportConfig,
    StokesTurbulence,
)
from gridfoam.meta.enums import (
    ApplicationType,
    DdtScheme,
    MeshMotion,
    RadiationModelType,
)
from gridfoam.meta.field_names import PRESSURE, VELOCITY
from gridfoam.physics.flow.viscosity import kinematic_viscosity
from gridfoam.post.forces import ForceEvaluator, ForceResult
from gridfoam.runner._validation import CaseSource, read_config, validate_case
from gridfoam.runner.fields import create_fields, initialise_flow
from gridfoam.runner.mesh import CaseMesh


@dataclass(frozen=True)
class FlowResult:
    """Final fields, optional forces and execution diagnostics.

    Fields retain their graphs and time histories. ``iterations`` counts
    SIMPLE updates or PISO/PIMPLE time steps, not inner correctors.
    ``convergence`` is present only for a convergence-controlled solve.
    The result is an observation, not a complete transient restart API.
    """

    velocity: CellField
    pressure: CellField
    phi: FaceField
    nu_eff: CellField
    iterations: int
    time: float
    performances: Performances
    convergence: IterationReport | None = None
    forces: ForceResult | None = None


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
    """

    grid: IGrid
    scheme: FvDiscretization
    solution: SolverProvider
    _config: GridfoamConfig
    _forces: ForceEvaluator | None

    def solve(
        self,
        initial_velocity: Tensor | None = None,
        *,
        steps: int | None = None,
        convergence: IterationControl | None = None,
        evaluate_forces: bool = False,
    ) -> FlowResult:
        """Differentiate the executed updates from initial U to final fields.

        Specify exactly one of ``steps`` or ``convergence``. ``steps``
        performs exactly that many updates, including for an already
        steady field. ``convergence`` is SIMPLE-only and differentiates
        the updates executed before stopping, not the stopping decision.
        YAML endTime and residualControl do not stop this loop.

        ``initial_velocity`` has shape (cells, 3), on the grid device.
        Conversion to the grid dtype preserves its gradient. If omitted,
        use the case's initial U. Pressure starts from the case; boundary
        correction and initial flux construction remain in the graph.
        Inputs are not modified. Viscosity comes from the case transport
        model, and boundary conditions stay the ones in the case.

        PISO/PIMPLE start at time zero with fixed deltaT and Euler history.
        ``evaluate_forces`` requires forceCoeff and evaluates the final
        fields with the same viscosity. No fields, CSV or VTK are written.
        The caller's no_grad/inference context is respected.

        Parameters
        ----------
        initial_velocity : Tensor, optional
            Cell velocity ``(cells, 3)`` on the grid device, or the case
            initial ``U`` when omitted.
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
            choice, forces lack forceCoeff, or ``initial_velocity`` is
            not a finite ``(cells, 3)`` tensor on the grid device.
        """
        if (steps is None) == (convergence is None):
            raise ValueError("specify exactly one of steps or convergence")
        if steps is not None and (type(steps) is not int or steps < 1):
            raise ValueError("steps must be a positive integer")
        if (
            convergence is not None
            and not self._config.simulator.fv_solution.steady
        ):
            raise ValueError(
                "convergence stopping requires a steady algorithm (SIMPLE)"
            )
        if evaluate_forces and self._forces is None:
            raise ValueError("evaluate_forces requires forceCoeff")
        # Lazy geometry caches created by an evaluation must remain usable
        # in a later training call. Keep the caller's gradient policy.
        grad_enabled = torch.is_grad_enabled()
        with torch.inference_mode(False), torch.set_grad_enabled(grad_enabled):
            return self._solve(
                initial_velocity, steps, convergence, evaluate_forces
            )

    def _solve(
        self,
        initial_velocity: Tensor | None,
        steps: int | None,
        convergence: IterationControl | None,
        evaluate_forces: bool,
    ) -> FlowResult:
        algorithm, velocity, pressure, phi, viscosity = self._initialise(
            initial_velocity
        )
        limit = steps if convergence is None else convergence.max_iterations
        assert limit is not None
        sim = self._config.simulator
        dt = None if sim.fv_solution.steady else sim.control.delta_t
        step_time = StepTime.steady() if dt is None else StepTime.transient(dt)
        report = None
        performances: Performances = ()
        for iteration in range(1, limit + 1):
            previous = (
                FlowState(velocity, pressure, phi).tensors()
                if convergence is not None
                else ()
            )
            result = algorithm.step(
                CouplingState(velocity, pressure, phi, viscosity), step_time
            )
            performances = result.performances
            failed = [
                record.name
                for record in performances
                if not record.performance.converged
            ]
            if failed:
                raise RuntimeError(
                    f"linear solves did not converge at step {iteration}: "
                    f"{failed}"
                )
            velocity, pressure, phi = (
                result.state.velocity,
                result.state.pressure,
                result.state.phi,
            )
            # Packing is used only for diagnostics, never to restore a
            # transient field: restoration would discard its old_time.
            current = FlowState(velocity, pressure, phi).tensors()
            if not all(torch.isfinite(value).all() for value in current):
                raise FloatingPointError(f"nonfinite flow at step {iteration}")
            if convergence is not None:
                report = convergence.check(previous, current, iteration)
                if report.converged:
                    break
        if report is not None and not report.converged:
            raise FlowConvergenceError(report)
        time = iteration * dt if dt is not None else 0.0
        forces = None
        if evaluate_forces:
            assert self._forces is not None
            forces = self._forces.evaluate(
                pressure, velocity, viscosity, time=time
            )
        return FlowResult(
            velocity,
            pressure,
            phi,
            viscosity,
            iteration,
            time,
            performances,
            report,
            forces,
        )

    def _initialise(
        self, initial_velocity: Tensor | None
    ) -> tuple[IFlowAlgorithm, CellField, CellField, FaceField, CellField]:
        sim = self._config.simulator
        fields = create_fields(self.grid, sim.conditions)
        if initial_velocity is not None:
            if initial_velocity.shape != (self.grid.num_cells, 3):
                raise ValueError("initial_velocity must have shape (cells, 3)")
            if initial_velocity.device != self.grid.device:
                raise ValueError("initial_velocity must be on the grid device")
            if (
                not initial_velocity.is_floating_point()
                or not torch.isfinite(initial_velocity).all()
            ):
                raise ValueError(
                    "initial_velocity requires finite floating values"
                )
            fields[VELOCITY] = fields[VELOCITY].with_data(
                initial_velocity.to(dtype=self.grid.dtype).clone()
            )
        phi = initialise_flow(fields, PRESSURE)
        viscosity = kinematic_viscosity(
            sim.flow_properties.transport, fields[VELOCITY]
        )
        viscosity = correct_boundary(
            viscosity.with_boundary_conditions(
                {patch: ZeroGradientBC() for patch in self.grid.patches}
            )
        )
        fv = sim.fv_solution
        algorithm = make_flow_algorithm(
            SolverContext(self.scheme, self.solution), fv
        )
        return algorithm, fields[VELOCITY], fields[PRESSURE], phi, viscosity

    def as_fixed_point(self) -> SimpleProblem:
        """Adapt the same preparation for a stationary SIMPLE adjoint.

        This adapter differentiates the initial flow state. It takes no
        parameter tensors; a nonempty parameter tuple is rejected.
        """
        if self._config.simulator.fv_solution.SIMPLE is None:
            raise ValueError("fixed-point adjoints require SIMPLE")

        def setup(parameters: TensorState) -> SimpleInputs:
            if parameters:
                raise ValueError("this adapter takes no parameters")
            algorithm, velocity, pressure, phi, viscosity = self._initialise(
                None
            )
            return SimpleInputs(
                algorithm, FlowState(velocity, pressure, phi), viscosity
            )

        return SimpleProblem(self.grid, setup)


@torch.inference_mode(False)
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
        Newtonian ``nu`` is not finite and positive, or ``validate_case``
        rejects the case.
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
    config: GridfoamConfig, scheme: FvDiscretization
) -> None:
    sim = config.simulator
    if sim.application is not ApplicationType.INCOMPRESSIBLE_FLOW:
        raise NotImplementedError("flow problems require incompressible flow")
    if config.fluxel.motion is not MeshMotion.STATIC:
        raise NotImplementedError("flow problems require a fixed static grid")
    properties = sim.flow_properties
    if not isinstance(properties.turbulence, StokesTurbulence):
        raise NotImplementedError("flow problems require laminar Stokes flow")
    if not isinstance(properties.transport, NewtonianTransportConfig):
        raise NotImplementedError("flow problems require Newtonian transport")
    if properties.boussinesq is not None or (
        properties.radiation is not None
        and properties.radiation.model is not RadiationModelType.NONE
    ):
        raise NotImplementedError("flow problems do not support heat/radiation")
    if sim.equations or sim.conditions.keys() - {VELOCITY, PRESSURE}:
        raise NotImplementedError("flow problems support only U and p")
    if sim.fv_solution.potential_flow is not None:
        raise NotImplementedError(
            "flow problems do not support potential-flow initialisation"
        )
    if (
        not math.isfinite(properties.transport.nu)
        or properties.transport.nu <= 0
    ):
        raise ValueError("Newtonian nu must be finite and positive")
    if not sim.fv_solution.steady:
        if scheme.ddt_scheme(VELOCITY).scheme is not DdtScheme.EULER:
            raise NotImplementedError(
                "transient flow problems require Euler ddt"
            )
        if sim.control.adjust_time_step or not math.isfinite(
            sim.control.delta_t
        ):
            raise NotImplementedError(
                "transient flow problems require fixed finite deltaT"
            )
        if (
            sim.fv_solution.PIMPLE is not None
            and sim.fv_solution.PIMPLE.residual_control
        ):
            raise NotImplementedError(
                "transient flow problems require fixed PIMPLE correctors"
            )
