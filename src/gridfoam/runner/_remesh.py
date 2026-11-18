"""Rebind a configured simulation after the mesh changes topology."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from gridfoam.core.fields import transfer_cell_fields
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.meta.field_names import NU
from gridfoam.runner._initialise import initialise_models
from gridfoam.runner.fields import create_fields

if TYPE_CHECKING:
    from gridfoam.runner.simulation import Simulation


def transfer_simulation(case: Simulation) -> None:
    """Transfer all cell fields and rebuild flux, models and time histories.

    Nearest-cell transfer preserves constants and bounds, not volume
    integrals. New phi is interpolated U dot Sf; the next pressure solve
    enforces continuity. Time histories and CN derivative memory restart
    together, using Euler startup for backward/CN after topology changes.

    Parameters
    ----------
    case : Simulation
        Case whose cell fields are transferred onto the current grid.
    """
    grid = case.mesh.grid
    templates = create_fields(grid, case.config.simulator.conditions)
    conditions = {
        name: value.boundary.patches
        for name, value in templates.items()
        if value.boundary is not None
    }
    fields = transfer_cell_fields(
        case.fields, grid, boundary_conditions=conditions
    )
    candidate = replace(
        case,
        fields=fields,
        fluxes={},
        algorithm=None,
        turbulence_state=None,
        radiation=None,
        memories={name: CrankNicolsonMemory() for name in case.memories},
        equation_memories={
            name: CrankNicolsonMemory() for name in case.equation_memories
        },
        initial_residuals=None,
    )
    initialise_models(candidate, previous_nu=fields.get(NU))
    case.fields, case.fluxes = candidate.fields, candidate.fluxes
    case.algorithm = candidate.algorithm
    case.turbulence_state = candidate.turbulence_state
    case.radiation = candidate.radiation
    case.memories = candidate.memories
    case.equation_memories = candidate.equation_memories
    case.initial_residuals = None
