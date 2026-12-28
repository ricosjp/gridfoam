"""Run YAML cases with scheduled snapshots and VTK conversion.

:class:`Runner` loads the configuration, builds a :class:`Simulation`,
and advances it with :class:`TimeControl`, :class:`PostProcessor` and
:class:`SnapshotWriter`. ``Runner.from_config(path).run()`` returns the last
:class:`StepResult` and ``iterate`` yields each one. ``before_step`` supports
moving boundaries; a custom writer can add surface snapshots.
Interrupted iterators keep snapshots for ``gridfoam.io.export_snapshots``.
``prepare_flow_problem`` prepares fixed-grid differentiable flow without
scheduled output. YAML paths are relative to the working directory.
"""

from gridfoam.runner.flow_problem import (
    FlowConvergenceError,
    FlowParameterLayout,
    FlowParameters,
    FlowProblem,
    FlowResult,
    prepare_flow_problem,
)
from gridfoam.runner.interfaces import (
    ICase,
    IMeshBuilder,
    ISnapshotWriter,
    RemeshRequest,
)
from gridfoam.runner.mesh import CaseMesh
from gridfoam.runner.output import SnapshotWriter
from gridfoam.runner.postprocess import PostProcessor
from gridfoam.runner.runner import Runner
from gridfoam.runner.simulation import Simulation
from gridfoam.runner.state import SimulationState, StepResult
from gridfoam.runner.time_control import TimeControl

__all__ = [
    "CaseMesh",
    "FlowConvergenceError",
    "FlowParameterLayout",
    "FlowParameters",
    "FlowProblem",
    "FlowResult",
    "ICase",
    "IMeshBuilder",
    "ISnapshotWriter",
    "PostProcessor",
    "RemeshRequest",
    "Runner",
    "Simulation",
    "SimulationState",
    "SnapshotWriter",
    "StepResult",
    "TimeControl",
    "prepare_flow_problem",
]
