"""Lid-driven cavity shared by the extension examples."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from gridfoam.meta.config import GridfoamConfig

_CAVITY = Path(__file__).parents[1] / "cavity" / "gridfoam" / "case.yaml"


def cavity_data(
    output_dir: Path, *, resolution: int, steps: int
) -> dict[str, Any]:
    """Load the cavity case on a ``resolution`` square grid, unvalidated.

    Parameters
    ----------
    output_dir : Path
        Destination of the output files.
    resolution : int
        Cells along each side.
    steps : int
        Time steps to run, each written.

    Returns
    -------
    dict
        CPU case, to amend before validation.
    """
    data = yaml.safe_load(_CAVITY.read_text())
    data["fluxel"]["root_resolution"] = [resolution, resolution, 1]
    sim = data["simulator"]
    sim["device"] = "cpu"
    control = sim["control"]
    control["endTime"] = steps * control["deltaT"]
    control["writeInterval"] = 1
    control["output"]["output_dir"] = str(output_dir)
    return data


def cavity_config(
    output_dir: Path, *, resolution: int, steps: int
) -> GridfoamConfig:
    """Load and validate the cavity case; see :func:`cavity_data`.

    Parameters
    ----------
    output_dir : Path
        Destination of the output files.
    resolution : int
        Cells along each side.
    steps : int
        Time steps to run, each written.

    Returns
    -------
    GridfoamConfig
        Validated CPU case.
    """
    return GridfoamConfig.model_validate(
        cavity_data(output_dir, resolution=resolution, steps=steps)
    )
