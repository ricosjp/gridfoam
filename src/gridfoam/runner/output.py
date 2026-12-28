"""Select fields for snapshots and convert the completed series to VTK."""

from __future__ import annotations

from typing import final, override

from gridfoam.io.snapshot import (
    start_snapshot_series,
    write_field_snapshot,
    write_fluxel_mesh_snapshot,
)
from gridfoam.io.vtk import export_snapshots
from gridfoam.meta.field_names import field_name
from gridfoam.runner.interfaces import ICase, ISnapshotWriter
from gridfoam.runner.state import StepResult


@final
class SnapshotWriter(ISnapshotWriter):
    """Field arrays per written step, converted to VTK at the end.

    ``conditions.<field>.export: false`` takes precedence over the output
    list. ``export_field_names`` adds derived fields such as ``nuEff``;
    default U/p names are harmless for an equations-only application.
    Breaking the loop early keeps the saved arrays; convert them with
    ``gridfoam.io.export_snapshots``. A mesh is saved once per ``grid_id``
    before the first fields that use it.
    """

    def __init__(self) -> None:
        self._saved_grids: set[int] = set()

    @override
    def start(self, case: ICase) -> None:
        """Save the initial mesh and start the list of saved samples."""
        self._saved_grids.clear()
        self._save_mesh(case)
        start_snapshot_series(case.config.simulator.control.output)

    @override
    def write(self, case: ICase, state: StepResult) -> None:
        """Save opted-in fields, and the mesh after a remesh."""
        self._save_mesh(case)
        sim = case.config.simulator
        output = sim.control.output
        selected = {
            field_name(name)
            for name, cfg in sim.conditions.items()
            if cfg.export
        }
        selected.update(field_name(name) for name in output.export_field_names)
        selected.difference_update(
            field_name(name)
            for name, cfg in sim.conditions.items()
            if not cfg.export
        )
        fields = {
            name: value
            for name, value in state.fields.items()
            if name in selected
        }
        write_field_snapshot(
            output,
            fields,
            state.index,
            state.time,
            grid_id=case.mesh.grid_id,
            face_fields=state.fluxes if output.debug_face else None,
        )

    @override
    def finish(self, case: ICase) -> None:
        """Build VTK datasets after the time loop has completed normally."""
        export_snapshots(case.config.simulator.control.output)

    def _save_mesh(self, case: ICase) -> None:
        mesh = case.mesh
        if mesh.grid_id in self._saved_grids:
            return
        write_fluxel_mesh_snapshot(
            case.config.simulator.control.output,
            mesh.fluxel_mesh,
            mesh.grid_id,
            collapse=mesh.grid.collapse_map,
        )
        self._saved_grids.add(mesh.grid_id)
