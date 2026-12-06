"""Drive a configured case from YAML to its final step.

:class:`Runner` prepares the case and fixes the order of a run::

    prepare:  CaseMesh → create_fields → Simulation → initialise_models
    iterate:  ISnapshotWriter.start
              per step: before_step → TimeControl.advance → Simulation.step
                        → PostProcessor.record → ISnapshotWriter.write
              ISnapshotWriter.finish

``before_step`` supports moving boundaries; ``writer`` supports additional
output such as the moving body surface.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

from gridfoam.fv.interfaces import IDiscretization
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import PHI
from gridfoam.post.regions import IRegion
from gridfoam.runner._initialise import initialise_models
from gridfoam.runner._loader import load_case
from gridfoam.runner._validation import CaseSource
from gridfoam.runner.fields import BoundaryOverrides, create_fields
from gridfoam.runner.interfaces import ISnapshotWriter
from gridfoam.runner.mesh import CaseMesh
from gridfoam.runner.output import SnapshotWriter
from gridfoam.runner.physics_modules import IPhysicsModule
from gridfoam.runner.postprocess import PostProcessor
from gridfoam.runner.simulation import AlgorithmFactory, Simulation
from gridfoam.runner.state import RunState
from gridfoam.runner.time_control import TimeControl

logger = logging.getLogger(__name__)

type BeforeStep = Callable[[Simulation, int, float], None]


@dataclass
class Runner:
    """Prepare and advance one case with scheduled output.

    Build with :meth:`from_config`, which validates the case; pass
    ``writer`` to add case-specific output to the normal field snapshots.

    Attributes
    ----------
    config : GridfoamConfig
        Validated case settings.
    writer : ISnapshotWriter
        Field snapshots and their VTK conversion.
    regions : mapping of str to IRegion
        Regions that ``regionStatistics`` queries name instead of a box.

    Examples
    --------
    >>> state = Runner.from_config("examples/cavity/gridfoam/case.yaml").run()
    >>> velocity = state.fields["U"]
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

        Build a runner with this rather than the constructor, which does
        not validate ``config``.

        Parameters
        ----------
        source : str or Path or GridfoamConfig
            YAML path or an already loaded configuration. Paths inside
            the YAML stay relative to the working directory.
        writer : ISnapshotWriter, optional
            Output in place of the default field snapshots.
        regions : mapping of str to IRegion, optional
            Regions that ``regionStatistics`` queries name.

        Returns
        -------
        Runner
            Runner for the validated case.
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

        The keyword arguments plug user code in before the models are
        assembled; see :meth:`Simulation.create`.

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
            initialisation when configured.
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
        return initialise_models(case, potential=True)

    def iterate(
        self,
        case: Simulation | None = None,
        *,
        before_step: BeforeStep | None = None,
    ) -> Iterator[RunState]:
        """Advance a case and yield each completed step.

        SIMPLE convergence ends the run. PISO and PIMPLE continue to
        endTime, including a shortened last step. Snapshots are written
        before yielding when the write schedule, endTime or convergence
        calls for it. The writer finishes after the iterator is fully
        consumed; breaking early keeps the saved arrays.

        Parameters
        ----------
        case : Simulation, optional
            Prepared case, or a new one from :meth:`prepare`.
        before_step : callable, optional
            ``before_step(case, index, time)`` runs before time advances;
            ``index`` is the upcoming step and ``time`` the last completed
            time. It may call ``case.remesh``.

        Yields
        ------
        RunState
            Fields and solve records after one completed step.
        """
        case = self.prepare() if case is None else case
        clock = TimeControl(case.config.simulator.control)
        observer = PostProcessor(case, self.regions)
        self.writer.start(case)
        while not clock.finished:
            if before_step is not None:
                before_step(case, clock.index + 1, clock.time)
            dt, dt0 = clock.advance(case.fluxes.get(PHI))
            try:
                state = case.step(clock.index, clock.time, dt, dt0)
                state = observer.record(
                    case, state, final=clock.finished or state.converged
                )
            except Exception as exc:
                exc.add_note(
                    f"at step {clock.index}, time {clock.time:g}, deltaT {dt:g}"
                )
                raise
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
    ) -> RunState:
        """Run to completion and return the last step.

        Parameters
        ----------
        case : Simulation, optional
            Prepared case, or a new one from :meth:`prepare`.
        before_step : callable, optional
            Hook passed to :meth:`iterate`.

        Returns
        -------
        RunState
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
