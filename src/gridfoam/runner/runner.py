"""Run a case with scheduled diagnostics and output.

``Runner.prepare`` builds a simulation. Each pass through ``iterate``
calls the optional ``before_step`` callback, advances time, steps the
simulation and records diagnostics. The writer saves scheduled results
before the caller receives each step.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

from gridfoam.fv.interfaces import IDiscretization
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import PHI
from gridfoam.post.regions.interfaces import IRegion
from gridfoam.runner._initialize import start_models
from gridfoam.runner._loader import load_case
from gridfoam.runner._validation import CaseSource
from gridfoam.runner.fields import BoundaryOverrides, create_fields
from gridfoam.runner.interfaces import ISnapshotWriter
from gridfoam.runner.mesh import CaseMesh
from gridfoam.runner.output import SnapshotWriter
from gridfoam.runner.physics_modules.interfaces import IPhysicsModule
from gridfoam.runner.postprocess import PostProcessor
from gridfoam.runner.simulation import AlgorithmFactory, Simulation
from gridfoam.runner.state import StepResult
from gridfoam.runner.time_control import TimeControl, step_context

logger = logging.getLogger(__name__)

type BeforeStep = Callable[[Simulation, int, float], None]


@dataclass
class Runner:
    """Run a configured simulation and save results at scheduled intervals.

    Use :meth:`from_config` to validate a case. Call :meth:`run` for the final
    result or :meth:`iterate` to inspect each step. To change the initial
    fields, call :meth:`prepare` and pass the simulation to either method.

    Attributes
    ----------
    config : GridfoamConfig
        Case settings used to build each new simulation.
    writer : ISnapshotWriter
        A custom writer replaces :class:`SnapshotWriter`. Delegate to a
        ``SnapshotWriter`` inside your writer to keep field snapshots and VTK
        output alongside your own files.
    regions : mapping of str to IRegion
        Named regions available to ``regionStatistics`` queries.

    Examples
    --------
    Run the small CPU cavity from the repository root. This case allows
    overwriting previous results in ``examples/optimize/lid_velocity/outputs``.

    >>> from gridfoam.runner import Runner
    >>> runner = Runner.from_config("examples/optimize/lid_velocity/case.yaml")
    >>> result = runner.run()
    >>> result.index, result.velocity.data.shape
    (20, torch.Size([64, 3]))
    """

    config: GridfoamConfig
    writer: ISnapshotWriter = field(default_factory=SnapshotWriter)
    regions: Mapping[str, IRegion] = field(default_factory=dict)

    @classmethod
    def from_config(
        cls,
        source: CaseSource,
        *,
        writer: ISnapshotWriter | None = None,
        regions: Mapping[str, IRegion] | None = None,
    ) -> Runner:
        """Load and validate a case.

        This factory validates the settings and checks for output conflicts.
        Calling the constructor directly skips both checks.

        Parameters
        ----------
        source : str or Path or GridfoamConfig
            YAML path or an already loaded configuration. Paths inside
            the YAML stay relative to the working directory.
        writer : ISnapshotWriter, optional
            Writer for this run. Defaults to :class:`SnapshotWriter`.
        regions : mapping of str to IRegion, optional
            Map each region name used in a query to its geometry.

        Returns
        -------
        Runner
            Runner for the validated case.

        Raises
        ------
        ValueError
            Case settings, fields or solver selections are invalid.
        FileExistsError
            Existing results conflict with ``overwrite_file: false``.
        """
        return cls(
            load_case(source),
            SnapshotWriter() if writer is None else writer,
            dict(regions or {}),
        )

    def prepare(
        self,
        *,
        scheme: IDiscretization | None = None,
        solution: ISolverProvider | None = None,
        modules: Sequence[IPhysicsModule] = (),
        algorithm_factory: AlgorithmFactory | None = None,
        boundary_conditions: BoundaryOverrides | None = None,
    ) -> Simulation:
        """Build the mesh, fields and models of a runnable case.

        Supply custom components before the models are assembled.
        See :meth:`Simulation.create` for how they are connected.

        Parameters
        ----------
        scheme : IDiscretization, optional
            ``fvSchemes`` lookup replacing the configured one.
        solution : ISolverProvider, optional
            Linear solvers replacing the configured ones.
        modules : sequence of IPhysicsModule, optional
            User modules run after the configured ones.
        algorithm_factory : AlgorithmFactory, optional
            Builds the flow algorithm in place of the configured one,
            again after every remesh.
        boundary_conditions : BoundaryOverrides, optional
            Patch conditions replacing configured ones, by field and
            patch, again after every remesh.

        Returns
        -------
        Simulation
            Case ready for its first step, including potential-flow
            initialization when configured.
        """
        config = self.config
        mesh = CaseMesh.from_config(config)
        fields = create_fields(mesh.grid, config.simulator.conditions)
        case = Simulation.create(
            config,
            mesh,
            fields,
            scheme=scheme,
            solution=solution,
            modules=modules,
            algorithm_factory=algorithm_factory,
            boundary_conditions=boundary_conditions,
        )
        return start_models(case)

    def iterate(
        self,
        case: Simulation | None = None,
        *,
        before_step: BeforeStep | None = None,
    ) -> Iterator[StepResult]:
        """Advance a case and yield each completed step.

        Each run starts its clock at zero. SIMPLE can stop at convergence.
        PISO and PIMPLE advance to ``endTime``, shortening the last step
        if needed. Diagnostics and any scheduled or final write happen
        before each yield.

        Consume the iterator fully to call the writer's ``finish`` method.
        If you stop early, use :func:`~gridfoam.io.export_snapshots` to
        convert snapshots already saved by the default writer.

        Parameters
        ----------
        case : Simulation, optional
            Prepared case, or a new one from :meth:`prepare`.
        before_step : callable, optional
            ``before_step(case, index, time)`` runs before time advances.
            ``index`` is the upcoming step and ``time`` the last completed
            time. It may call ``case.remesh``.

        Yields
        ------
        StepResult
            Fields, linear solve records and diagnostics for this step.

        Examples
        --------
        Collect step numbers without retaining the field tensors. The
        default writer can overwrite earlier output for this example.

        >>> from gridfoam.runner import Runner
        >>> path = "examples/optimize/lid_velocity/case.yaml"
        >>> runner = Runner.from_config(path)
        >>> steps = [result.index for result in runner.iterate()]
        >>> steps[0], steps[-1]
        (1, 20)
        """
        case = self.prepare() if case is None else case
        clock = TimeControl(case.config.simulator.control)
        observer = PostProcessor(case, self.regions)
        self.writer.start(case)
        while not clock.finished:
            if before_step is not None:
                before_step(case, clock.index + 1, clock.time)
            dt, dt0 = clock.advance(case.fluxes.get(PHI))
            state = case.step(clock.index, clock.time, dt, dt0)
            with step_context(clock.index, clock.time, dt):
                state = observer.record(
                    case, state, final=clock.finished or state.converged
                )
            if clock.should_write(converged=state.converged):
                self.writer.write(case, state)
            logger.info(
                "step=%d time=%g deltaT=%g",
                state.index,
                state.time,
                state.delta_t,
            )
            yield state
            if state.converged:
                logger.info("Simulation converged at step=%d", state.index)
                break
        self.writer.finish(case)

    def run(
        self,
        case: Simulation | None = None,
        *,
        before_step: BeforeStep | None = None,
    ) -> StepResult:
        """Run the simulation to completion and return its final result.

        Parameters
        ----------
        case : Simulation, optional
            Prepared case, or a new one from :meth:`prepare`.
        before_step : callable, optional
            Callback with the same arguments and timing as :meth:`iterate`.

        Returns
        -------
        StepResult
            Fields and solve records of the last completed step.

        Raises
        ------
        RuntimeError
            The clock finished before any step ran.
        """
        last = None
        for state in self.iterate(case, before_step=before_step):
            last = state
        if last is None:
            raise RuntimeError("the run finished without a step")
        return last
