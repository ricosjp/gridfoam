"""Bundled asset cases shared by the physics-module tests."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from gridfoam.meta.config import GridfoamConfig

ASSETS = Path(__file__).parents[4] / "assets"


@pytest.fixture
def load_case() -> Callable[..., GridfoamConfig]:
    """Load a bundled asset case, optionally with P1 radiation enabled.

    Returns
    -------
    callable
        ``load_case(path, *, radiation=False) -> GridfoamConfig``, where
        ``path`` is relative to ``assets/``.
    """

    def load(path: str, *, radiation: bool = False) -> GridfoamConfig:
        data = yaml.safe_load((ASSETS / path).read_text())
        if radiation:
            data["simulator"]["properties"]["radiation"] = {"model": "P1"}
        return GridfoamConfig.model_validate(data)

    return load
