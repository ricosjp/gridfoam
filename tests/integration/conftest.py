"""Slip-channel case shared by algorithm and runner tests."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from tests.helpers.cases import build_flow_case

from gridfoam.meta.config import GridfoamConfig
from gridfoam.runner.runner import Runner
from gridfoam.runner.state import RunState


@pytest.fixture
def flow_case(tmp_path: Path) -> Callable[..., GridfoamConfig]:
    """Build a laminar slip channel whose output directory is ``tmp_path``.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Per-test directory supplied by pytest.

    Returns
    -------
    callable
        ``flow_case(**options) -> GridfoamConfig``. Keyword arguments are
        those of :func:`tests.helpers.cases.build_flow_case` except
        ``directory``.
    """

    def build(
        *,
        algorithm: str = "SIMPLE",
        end_time: float = 1.0,
        delta_t: float = 1.0,
        ddt: str | None = None,
        residual: dict[str, float] | None = None,
        n_outer: int = 3,
        n_correctors: int = 1,
        resolution: tuple[int, int, int] = (4, 4, 1),
        upper: tuple[float, float, float] = (1.0, 1.0, 0.1),
        motion: str = "static",
        mesh_path: Path | None = None,
        device: str = "cpu",
    ) -> GridfoamConfig:
        return build_flow_case(
            tmp_path,
            algorithm=algorithm,
            end_time=end_time,
            delta_t=delta_t,
            ddt=ddt,
            residual=residual,
            n_outer=n_outer,
            n_correctors=n_correctors,
            resolution=resolution,
            upper=upper,
            motion=motion,
            mesh_path=mesh_path,
            device=device,
        )

    return build


@pytest.fixture
def completed_steps() -> Callable[[GridfoamConfig], list[RunState]]:
    """Run a prepared case and return each completed step.

    Returns
    -------
    callable
        ``completed_steps(config) -> list[RunState]``.
    """

    def run(config: GridfoamConfig) -> list[RunState]:
        return list(Runner.from_config(config).iterate())

    return run
