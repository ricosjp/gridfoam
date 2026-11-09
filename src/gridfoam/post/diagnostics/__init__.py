"""Continuity and component solver diagnostics."""

from gridfoam.post.diagnostics.collector import (
    ContinuityError,
    DiagnosticsCollector,
    aggregate_performances,
)
from gridfoam.post.diagnostics.continuity import compute_continuity_error

__all__ = [
    "ContinuityError",
    "DiagnosticsCollector",
    "aggregate_performances",
    "compute_continuity_error",
]
