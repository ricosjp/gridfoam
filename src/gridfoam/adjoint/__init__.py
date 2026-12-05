"""Adjoint methods and replayable problem adapters, separate from flow steps."""

from gridfoam.adjoint.fixed_point import FixedPointAdjoint
from gridfoam.adjoint.flow_state import FlowState
from gridfoam.adjoint.interfaces import (
    IAdjointMethod,
    IAdjointProblem,
    IFixedPointProblem,
)
from gridfoam.adjoint.result import (
    AdjointConvergenceError,
    AdjointDiagnostics,
    AdjointResult,
    IterationControl,
    IterationReport,
)
from gridfoam.adjoint.simple import SimpleInputs, SimpleProblem
from gridfoam.adjoint.state import TensorState

__all__ = [
    "AdjointConvergenceError",
    "AdjointDiagnostics",
    "AdjointResult",
    "FixedPointAdjoint",
    "FlowState",
    "IAdjointMethod",
    "IAdjointProblem",
    "IFixedPointProblem",
    "IterationControl",
    "IterationReport",
    "SimpleInputs",
    "SimpleProblem",
    "TensorState",
]
