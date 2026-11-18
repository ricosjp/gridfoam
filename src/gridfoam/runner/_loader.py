"""Load a case and check that it can run and write its output."""

from __future__ import annotations

from gridfoam.fv.discretization import FvDiscretization
from gridfoam.io.paths import (
    grid_snapshot_path,
    snapshot_dir,
    snapshot_series_path,
)
from gridfoam.meta.config import GridfoamConfig
from gridfoam.runner._config import CaseSource, read_config, validate_case
from gridfoam.runner.postprocess import output_paths
from gridfoam.runner.time_control import validate_time_control


def load_case(source: CaseSource) -> GridfoamConfig:
    """Read YAML and validate time control, fields, solvers and output.

    Without ``overwrite_file``, existing snapshots, VTK files or reports
    in the output directory are rejected before any mesh is built.
    """
    config = read_config(source)
    sim = config.simulator
    validate_time_control(
        sim.control, steady=sim.fv_solution.SIMPLE is not None
    )
    validate_case(config, FvDiscretization(sim.fv_schemes))
    output = sim.control.output
    if not output.overwrite_file:
        existing = [
            grid_snapshot_path(output, 0),
            snapshot_series_path(output),
            *snapshot_dir(output).glob("fields_*.npz"),
            *output_paths(config),
            *output.output_dir.glob(f"{output.base_name}_*.vt?"),
            *output.output_dir.glob(f"{output.base_name}_*.pvd"),
        ]
        if any(path.exists() for path in existing):
            raise FileExistsError(
                f"output already exists in {output.output_dir}"
            )
    return config
