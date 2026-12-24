"""Rebind a configured simulation after the mesh changes topology."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from gridfoam.boundary.conditions.basic import DirichletBC
from gridfoam.core.fields import transfer_cell_fields
from gridfoam.equation.context import TimeHistory
from gridfoam.meta.field_names import NU
from gridfoam.runner._initialize import rebuild_models
from gridfoam.runner.fields import create_fields, override_boundaries
from gridfoam.runner.interfaces import IMeshBuilder
from gridfoam.runner.state import CaseState

if TYPE_CHECKING:
    from gridfoam.runner.simulation import Simulation


def check_remesh_inputs(case: Simulation) -> None:
    """Reject fixed arrays tied to the old face order before calling Fluxel.

    Parameters
    ----------
    case : Simulation
        Published case whose boundary conditions will be reused.
    """
    for name, field in case.fields.items():
        if field.boundary is None:
            continue
        for patch, condition in field.boundary.patches.items():
            if isinstance(condition, DirichletBC) and (
                tuple(condition.value.shape) != field.component_shape
            ):
                raise ValueError(
                    f"cannot remesh {name}.{patch} with per-face fixed values; "
                    "compute values from the patch in a LocalBoundaryCondition"
                )


def transfer_simulation(
    case: Simulation, candidate: IMeshBuilder
) -> Simulation:
    """Transfer all cell fields and rebuild flux, models and time histories.

    Nearest-cell transfer preserves constants and bounds, not volume
    integrals. New phi is interpolated U dot Sf; the next pressure solve
    enforces continuity. Time histories and CN derivative memory restart
    together, using Euler startup for backward/CN after topology changes.
    ``case`` is not changed.

    Parameters
    ----------
    case : Simulation
        Published case, kept intact if any reconstruction step fails.
    candidate : IMeshBuilder
        New grid snapshot prepared by the mesh builder.

    Returns
    -------
    Simulation
        Copy of ``case`` initialized on the current grid.
    """
    grid = candidate.grid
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
    return rebuild_models(
        replace(
            case,
            mesh=candidate,
            state=fresh,
            algorithm=None,
            initial_residuals=None,
        ),
        previous_nu=fields.get(NU),
    )
