"""Fixed pressure boundaries and gauges of disconnected fluid regions."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from gridfoam.boundary.conditions.flow import InletOutletBC
from gridfoam.core.fields import (
    BoundaryEvaluation,
    BoundaryField,
    CellField,
    FaceField,
)
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config.fvsolution import DEFAULT_ABSOLUTE_FLUX_TOLERANCE

logger = logging.getLogger(__name__)


_CONTINUITY_TOLERANCE = 1.0e-8
"""Relative imbalance ``adjustPhi`` accepts when no outflow can absorb it.

OpenFOAM ``adjustPhi`` uses the same literal.
"""


def continuity_tolerance(
    total: Float[Tensor, " N"], absolute: float
) -> Float[Tensor, " N"]:
    """Largest net flux accepted as balanced in each region.

    Relative and roundoff limits scale with the local throughput. An
    absolute floor covers a stagnant region independently of other flows.

    Parameters
    ----------
    total : Tensor
        Sum of the flux magnitudes of each region.
    absolute : float
        Per-region floor in the same units as the flux.

    Returns
    -------
    Tensor
        Detached absolute limits, in the units of ``total``.
    """
    relative = max(_CONTINUITY_TOLERANCE, torch.finfo(total.dtype).eps)
    return (relative * total.detach()).clamp_min(absolute)


def _evaluated_anchors(
    grid: IGrid, values: BoundaryEvaluation
) -> Iterator[Tensor]:
    """Use the normal-gradient coefficients of the assembled Laplacian."""
    # Snapped cells have no gradient coupling and are constrained directly.
    yield values.fixed_cells
    for patches in grid.patches.values():
        for patch in patches:
            gradient = values.gradient_internal.on_patch(patch)
            yield patch.adj_cells[(patch.mag_Sf > 0) & (gradient != 0)]


def _predicted_anchors(
    grid: IGrid, boundary: BoundaryField, phi: FaceField | None
) -> Iterator[Tensor]:
    """Recompute active faces because even snapped cells may be stale."""
    for name, condition in boundary.patches.items():
        if not condition.fixes_value:
            continue
        for patch in grid.patches[name]:
            active = (patch.mag_Sf > 0) | patch.near_boundary
            if isinstance(condition, InletOutletBC):
                if phi is None:
                    raise ValueError(
                        "inletOutlet needs flux or evaluated pressure"
                    )
                active = active & condition.inflow(phi, patch)
            yield patch.adj_cells[active]


@dataclass(frozen=True, eq=False)
class PressureReference:
    """One pressure or potential gauge per unanchored region."""

    cells: Int[Tensor, " R"]
    values: Float[Tensor, " R"]
    absolute_flux_tolerance: float = DEFAULT_ABSOLUTE_FLUX_TOLERANCE


@dataclass(frozen=True, eq=False)
class PressureRegions:
    """Which regions need flux balancing and a pressure reference.

    Connectivity belongs to the grid. The set of fixed regions belongs to
    the current field and may differ between pressure and velocity potential.
    """

    grid: IGrid
    unanchored: Bool[Tensor, " R"]
    absolute_flux_tolerance: float = DEFAULT_ABSOLUTE_FLUX_TOLERANCE

    @classmethod
    def from_field(
        cls,
        field: CellField,
        *,
        phi: FaceField | None = None,
        absolute_flux_tolerance: float = DEFAULT_ABSOLUTE_FLUX_TOLERANCE,
    ) -> PressureRegions:
        """Inspect live fixed-value faces and snapped cells once per pass.

        Parameters
        ----------
        field : CellField
            Field whose boundary conditions fix its level.
        phi : FaceField, optional
            Use this predicted flux to select inflow before balancing.
            Otherwise inspect the evaluated pressure coefficients.
        absolute_flux_tolerance : float, optional
            Absolute imbalance allowed in each region, in flux units.

        Returns
        -------
        PressureRegions
            Regions without a prescribed value on the current grid.
        """
        components = field.grid.components
        fixed = torch.zeros_like(components.first, dtype=torch.bool)
        boundary = field.boundary
        if boundary is not None:
            anchors = (
                _evaluated_anchors(field.grid, boundary.values)
                if phi is None
                and field.is_scalar
                and boundary.values is not None
                else _predicted_anchors(field.grid, boundary, phi)
            )
            for cells in anchors:
                # CUDA has no scatter_reduce kernel for booleans.
                fixed[components.labels[cells]] = True
        return cls(field.grid, ~fixed, absolute_flux_tolerance)

    @property
    def needs_reference(self) -> bool:
        """Whether any component has an undetermined level."""
        return bool(self.unanchored.any())

    def reference(
        self, cell: int | None, value: float | None, label: str
    ) -> PressureReference | None:
        """Choose a gauge for each unanchored component.

        Parameters
        ----------
        cell : int or None
            Configured reference cell, required if every region is free.
        value : float or None
            Level prescribed at the reference cell.
        label : str
            Field label in the settings, typically p or Phi.

        Returns
        -------
        PressureReference or None
            Gauges for the solve, using zero in other unanchored regions.
        """
        missing = self.unanchored
        if not missing.any():
            return None
        configured = self._configured_reference(cell, value, label)
        components = self.grid.components
        first = components.first
        levels = self.grid.cell_volumes.new_zeros(first.shape)
        automatic = missing.clone()
        if configured is not None:
            cell, value = configured
            region = components.labels[cell]
            first = first.clone()
            first[region] = cell
            levels[region] = value
            automatic[region] = False
        if logger.isEnabledFor(logging.INFO) and automatic.any():
            logger.info(
                "Automatic %s reference = 0 at cells %s",
                label,
                first[automatic].tolist(),
            )
        return PressureReference(
            first[missing], levels[missing], self.absolute_flux_tolerance
        )

    def _configured_reference(
        self, cell: int | None, value: float | None, label: str
    ) -> tuple[int, float] | None:
        """Validate the user-specified gauge before assigning automatic ones."""
        if (cell is None) != (value is None):
            raise ValueError(
                f"{label}RefCell and {label}RefValue are set together"
            )
        if cell is None or value is None:
            if self.unanchored.all():
                raise ValueError(
                    f"{label} has no fixed value; "
                    f"set {label}RefCell and {label}RefValue"
                )
            return None
        if not 0 <= cell < self.grid.num_cells:
            raise ValueError(
                f"{label} reference cell {cell} is outside the grid "
                f"0..{self.grid.num_cells - 1}"
            )
        return cell, value
