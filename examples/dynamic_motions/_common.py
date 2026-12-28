"""Shared helpers for moving-boundary IBM examples."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import final, override

import pyvista as pv
import torch

from gridfoam.boundary.conditions.basic import DirichletBC
from gridfoam.io import write_pvd
from gridfoam.io.paths import format_index_label
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.config.base import Float3
from gridfoam.meta.field_names import VELOCITY
from gridfoam.runner import (
    ICase,
    ISnapshotWriter,
    Runner,
    Simulation,
    SnapshotWriter,
    StepResult,
)


def configure_run_logger(
    name: str = "gridfoam.examples.dynamic_motions",
) -> logging.Logger:
    """Attach a single stream handler for example scripts."""
    log = logging.getLogger(name)
    formatter = logging.Formatter("%(message)s")
    log.handlers.clear()
    log.setLevel(logging.INFO)
    log.propagate = False

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    log.addHandler(console_handler)
    return log


def write_square_prism_stl(
    path: Path,
    *,
    bounds: tuple[float, float, float, float, float, float],
) -> Path:
    """Write a prism at rest using (xmin, xmax, ymin, ymax, zmin, zmax)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pv.Box(bounds=bounds, quads=False).triangulate().save(path)
    return path


def immersed_wall_velocity(
    case: Simulation,
    patch_name: str = "_default",
) -> Float3:
    """Read the uniform lab-frame wall velocity from the simulation's U."""
    field = case.fields[VELOCITY]
    bc = (
        None
        if field.boundary is None
        else field.boundary.patches.get(patch_name)
    )
    if not isinstance(bc, DirichletBC):
        raise ValueError(
            f"immersed patch {patch_name!r} must use a fixedValue wall"
        )
    if bc.value.shape != (3,) or not torch.isfinite(bc.value).all():
        raise ValueError(
            "body translation requires one finite wall-velocity vector"
        )
    ux, uy, uz = bc.value.tolist()
    return float(ux), float(uy), float(uz)


def set_immersed_wall_velocity(
    case: Simulation,
    velocity: Float3,
    patch_name: str = "_default",
) -> None:
    """Replace the wall condition and discard evaluated boundary values.

    Fields belong to Simulation, not the grid. Replacing the field leaves
    previous fields and their boundary conditions unchanged. Call
    ``refresh_flux`` afterwards to evaluate the new wall and pressure BCs.
    """
    field = case.fields[VELOCITY]
    immersed_wall_velocity(case, patch_name)
    assert field.boundary is not None
    patches = dict(field.boundary.patches)
    patches[patch_name] = DirichletBC(field.data.new_tensor(velocity))
    case.state = case.state.with_fields(
        {VELOCITY: field.with_boundary_conditions(patches)}
    )


def refresh_flux(case: Simulation) -> None:
    """Rebuild phi from U and evaluate coupled velocity/pressure boundaries."""
    case.state = case.state.with_initial_flow(case.pressure_name)


@final
class SurfaceSnapshotWriter(ISnapshotWriter):
    """Field snapshots plus the translated body surface of each sample.

    Field snapshots are delegated to a wrapped :class:`SnapshotWriter`.
    The surface is read from the rest-position STL, moved on a copy by
    ``translation`` and saved as a separate VTU. ``finish`` also writes its
    PVD series.

    Attributes
    ----------
    translation : Float3
        Body displacement from its rest position, set by the motion loop.
    """

    def __init__(self, logger: logging.Logger) -> None:
        self._fields = SnapshotWriter()
        self._logger = logger
        self._surfaces: list[tuple[float, str]] = []
        self.translation: Float3 = (0.0, 0.0, 0.0)

    @override
    def start(self, case: ICase) -> None:
        self._fields.start(case)

    @override
    def write(self, case: ICase, state: StepResult) -> None:
        grid = state.velocity.grid
        mesh_path = case.mesh.mesh_path
        assert mesh_path is not None
        output = case.config.simulator.control.output
        path = output.output_dir / (
            f"{output.base_name}_surface_{format_index_label(state.index)}.vtu"
        )
        if path.exists() and not output.overwrite_file:
            raise FileExistsError(path)
        self._fields.write(case, state)
        surface = pv.read(mesh_path)
        assert isinstance(surface, pv.PolyData)
        translation = self.translation
        surface.translate(translation, inplace=True)
        surface.cast_to_unstructured_grid().save(path)
        self._surfaces.append((state.time, path.name))
        self._logger.info(
            "step=%4d t=%.3f tx=%.3f cells=%d max|U|=%.4e",
            state.index,
            state.time,
            translation[0],
            grid.num_cells,
            state.velocity.data.norm(dim=1).max().item(),
        )

    @override
    def finish(self, case: ICase) -> None:
        self._fields.finish(case)
        output = case.config.simulator.control.output
        write_pvd(
            output.output_dir / f"{output.base_name}_surface.pvd",
            self._surfaces,
        )
        self._logger.info("wrote outputs under %s", output.output_dir)


def run_motion_case(
    config: GridfoamConfig,
    move_body: Callable[[Simulation, Float3], None],
    logger: logging.Logger,
) -> StepResult:
    """Translate at the configured wall velocity, solve, then save outputs.

    Before each step the body moves to its position at the end of that
    step, and the wall velocity and flux are refreshed. Both examples
    restart field histories when rebinding, and use Euler time
    integration. The runner's clock handles the final shortened step.
    """
    control = config.simulator.control
    if control.adjust_time_step:
        raise ValueError("motion examples require a fixed deltaT")
    writer = SurfaceSnapshotWriter(logger)
    runner = replace(Runner.from_config(config), writer=writer)
    case = runner.prepare()
    if not case.mesh.is_dynamic:
        raise ValueError("motion examples require fluxel.motion: dynamic")
    body_velocity = immersed_wall_velocity(case)
    logger.info(
        "dynamic motion: cells=%d U_wall=%s",
        case.mesh.grid.num_cells,
        body_velocity,
    )

    def before_step(case: Simulation, index: int, time: float) -> None:
        # With a fixed deltaT the step ends here, as TimeControl.advance.
        end = min(time + control.delta_t, control.end_time)
        ux, uy, uz = body_velocity
        writer.translation = (ux * end, uy * end, uz * end)
        move_body(case, writer.translation)
        set_immersed_wall_velocity(case, body_velocity)
        refresh_flux(case)

    return runner.run(case, before_step=before_step)
