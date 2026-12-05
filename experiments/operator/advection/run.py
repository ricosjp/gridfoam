# ruff: noqa: E402
"""Advect a hot blob with a frozen velocity."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[3])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from experiments.operator.fields import cell_field, hot_blob

from gridfoam.boundary.correct import correct_boundary, correct_inlet_outlet
from gridfoam.core.fields import CellField, FaceField
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.operators.flux import flux
from gridfoam.io import (
    export_snapshots,
    start_snapshot_series,
    write_field_snapshot,
)
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import load_config
from gridfoam.meta.field_names import PHI, TEMPERATURE, VELOCITY, FieldName
from gridfoam.runner.mesh import CaseMesh
from gridfoam.utils.dimensions import dimVolumetricFlux

logger = logging.getLogger(__name__)


def configure_run_logger(log_file: Path) -> None:
    """Log to stdout and ``log_file``."""
    formatter = logging.Formatter("%(message)s")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


def main() -> None:
    """Integrate ``ddt(T) + div(phi, T) = 0`` and write VTU samples."""
    log_file = Path(__file__).resolve().parent / "outputs" / "advection.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    configure_run_logger(log_file)
    config = load_config(Path(__file__).resolve().parent / "config.yaml")
    builder = CaseMesh.from_config(config)
    grid = builder.grid
    control = config.simulator.control
    schemes = FvDiscretization(config.simulator.fv_schemes)
    solver = config.simulator.fv_solution.solver("T")
    dt = control.delta_t
    temperature = hot_blob(
        cell_field(grid, TEMPERATURE, config.simulator.conditions["T"])
    )
    velocity = cell_field(grid, VELOCITY, config.simulator.conditions["U"])
    seed = FaceField.zeros(grid, dimVolumetricFlux, name=PHI)
    velocity = correct_inlet_outlet(velocity, seed)
    phi = flux(velocity).with_name(PHI)
    velocity = correct_inlet_outlet(velocity, phi)
    phi = flux(velocity).with_name(PHI)
    fields: dict[FieldName, CellField] = {VELOCITY: velocity}
    fields[TEMPERATURE] = temperature
    start_snapshot_series(control.output)
    write_field_snapshot(
        control.output, fields, 0, 0.0, grid_id=builder.grid_id
    )
    for step in range(1, control.n_steps + 1):
        temperature = temperature.store_old_time(dt, levels=1)
        matrix = schemes.fvm.ddt(temperature, dt) + schemes.fvm.div(
            phi, temperature
        )
        solved, performance = solve(matrix, solver, temperature.data)
        if not performance.converged:
            raise RuntimeError(f"temperature solve failed at step {step}")
        temperature = correct_boundary(temperature.with_data(solved))
        fields[TEMPERATURE] = temperature
        if step % int(control.write_interval) == 0 or step == control.n_steps:
            write_field_snapshot(
                control.output, fields, step, step * dt, grid_id=builder.grid_id
            )
            logger.info(
                "step=%4d min(T)=%.4e max(T)=%.4e",
                step,
                temperature.data.min().item(),
                temperature.data.max().item(),
            )
    export_snapshots(control.output)


if __name__ == "__main__":
    main()
