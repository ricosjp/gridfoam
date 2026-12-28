"""Reference vectors and report rows for post-processing tests."""

from __future__ import annotations

import csv
from pathlib import Path

import torch


def vector3(x: float, y: float, z: float) -> torch.Tensor:
    """Three components at the precision of the force calculations."""
    return torch.tensor((x, y, z), dtype=torch.float64)


def read_csv(path: Path) -> list[list[str]]:
    """Return the header and all rows as written, before conversion."""
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.reader(stream))
