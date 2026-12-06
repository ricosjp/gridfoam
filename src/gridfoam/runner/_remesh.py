"""Rebind a configured simulation after the mesh changes topology."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from gridfoam.core.fields import transfer_cell_fields
from gridfoam.equation.context import TimeHistory
from gridfoam.meta.field_names import NU
from gridfoam.runner._initialise import initialise_models
from gridfoam.runner.fields import create_fields, override_boundaries
from gridfoam.runner.state import CaseState

if TYPE_CHECKING:
    from gridfoam.runner.simulation import Simulation


def transfer_simulation(case: Simulation) -> Simulation:
    """Transfer all cell fields and rebuild flux, models and time histories.

    Nearest-cell transfer preserves constants and bounds, not volume
    integrals. New phi is interpolated U dot Sf; the next pressure solve
    enforces continuity. Time histories and CN derivative memory restart
    together, using Euler startup for backward/CN after topology changes.
    ``case`` is not changed.

    Parameters
    ----------
    case : Simulation
        Case whose cell fields are transferred onto its mesh's current
        grid.

    Returns
    -------
    Simulation
        Copy of ``case`` initialised on the current grid.
    """
    grid = case.mesh.grid
    templates = override_boundaries(
        create_fields(grid, case.config.simulator.conditions),
        case.boundary_conditions,
    )
    conditions = {
        name: value.boundary.patches
        for name, value in templates.items()
        if value.boundary is not None
    }
    fields = transfer_cell_fields(
        case.fields, grid, boundary_conditions=conditions
    )
    fresh = CaseState(
        fields, history=TimeHistory.fresh(case.state.history.memories)
    )
    return initialise_models(
        replace(case, state=fresh, algorithm=None, initial_residuals=None),
        previous_nu=fields.get(NU),
    )
