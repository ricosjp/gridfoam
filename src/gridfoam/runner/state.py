"""Completed step returned by a case and passed to observers and writers."""

from __future__ import annotations

from dataclasses import dataclass, field

from torch import Tensor

from gridfoam.core.fields import CellField, FaceField
from gridfoam.linalg.performance import Performances
from gridfoam.meta.field_names import PHI, PRESSURE, VELOCITY, FieldName
from gridfoam.post.diagnostics import ContinuityError
from gridfoam.post.forces import ForceResult


@dataclass(frozen=True)
class RunState:
    """Completed step with its fields and linear-solve records.

    ``converged`` means the entire steady run may stop. PIMPLE outer-loop
    convergence does not stop time advancement. Dictionaries are copied for
    each yielded state; retaining states retains their field tensors.
    With Boussinesq heat, the configured pressure is the reduced ``p_rgh``.
    ``continuity`` contains the current diagnostic even on unwritten steps.
    ``forces`` is present only when forceCoeff was evaluated on this step.
    ``regions`` holds differentiable tensors on regionStatistics evaluation
    steps, and is empty on other steps. Keeping them retains their graphs.

    Attributes
    ----------
    index : int
        Step number, starting at one.
    time : float
        Simulation time after the step.
    delta_t : float
        Width of the step.
    fields : dict of FieldName to CellField
        Cell fields after the step.
    fluxes : dict of FieldName to FaceField
        Face fluxes after the step.
    performances : tuple of SolveRecord
        Linear solves of the step, in order.
    converged : bool
        Whether a steady run met its residual control.
    pressure_name : FieldName
        Name of the solved pressure, ``p`` or ``p_rgh``.
    forces : ForceResult or None
        Forces evaluated on this step.
    continuity : ContinuityError or None
        Continuity diagnostic of this step.
    regions : dict of str to Tensor
        Region statistics evaluated on this step.
    """

    index: int
    time: float
    delta_t: float
    fields: dict[FieldName, CellField]
    fluxes: dict[FieldName, FaceField]
    performances: Performances
    converged: bool
    pressure_name: FieldName = PRESSURE
    forces: ForceResult | None = None
    continuity: ContinuityError | None = None
    regions: dict[str, Tensor] = field(default_factory=dict)

    @property
    def velocity(self) -> CellField:
        """Velocity field after the completed step."""
        return self.fields[VELOCITY]

    @property
    def pressure(self) -> CellField:
        """Configured pressure field; ``p_rgh`` for Boussinesq flow."""
        return self.fields[self.pressure_name]

    @property
    def phi(self) -> FaceField:
        """Scalar volume flux after the completed step."""
        return self.fluxes[PHI]
