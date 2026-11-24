"""PISO flow around a translating square prism on a fixed background mesh.

Run from the repository root:
    uv run python examples/dynamic_motions/update_ib/run.py

The refinement corridor covers the whole travel path. Updating immersed
geometry returns a new grid while retaining the background topology, so
fields must be rebound before solving. The wall velocity in config.yaml
also determines the geometric translation. AMR also splits the
thickness; with empty front and back the runner merges each stack back
into one cell, so the case stays 2-D.
"""

from __future__ import annotations

import sys
from pathlib import Path

from gridfoam.meta.config import load_config
from gridfoam.meta.config.base import Float3
from gridfoam.runner import Simulation

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.dynamic_motions._common import (  # noqa: E402
    configure_run_logger,
    run_motion_case,
    write_square_prism_stl,
)

_CASE = Path("examples/dynamic_motions/update_ib/config.yaml")
# Rest-position prism (xmin, xmax, ymin, ymax, zmin, zmax).
# The prism is longer than the 0.1 slab, so its end caps lie outside the
# domain and every layer of the empty direction sees the same surface.
BODY_BOUNDS = (0.40, 0.60, 0.40, 0.60, -0.05, 0.15)


def move_body(case: Simulation, translation: Float3) -> None:
    """Update geometry and map fields before the next flow solve."""
    previous = case.mesh.grid
    # Map cell fields onto the updated grid and rebuild boundaries and fluxes.
    grid = case.remesh(translation=translation)
    if grid.num_cells != previous.num_cells:
        raise RuntimeError("update_ib must keep background topology fixed")


def main() -> None:
    """Run the configured motion and write volume and surface VTK series."""
    if not _CASE.is_file():
        raise SystemExit("run from the repository root")
    logger = configure_run_logger("gridfoam.examples.update_ib")
    config = load_config(_CASE)
    assert config.fluxel.mesh_path is not None
    if not config.fluxel.mesh_path.is_file():
        write_square_prism_stl(config.fluxel.mesh_path, bounds=BODY_BOUNDS)
    run_motion_case(config, move_body, logger)


if __name__ == "__main__":
    main()
