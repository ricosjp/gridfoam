"""Fixtures shared by unit and integration tests."""

from __future__ import annotations

import pytest
import torch

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from tests.helpers.grids import make_grid, refined_grid


def pytest_configure(config: pytest.Config) -> None:
    """Register the GPU marker used by CUDA agreement tests."""
    config.addinivalue_line(
        "markers",
        "gpu: test places tensors on CUDA",
    )


@pytest.fixture(autouse=True)
def _skip_gpu_without_cuda(request: pytest.FixtureRequest) -> None:
    """Skip a ``gpu`` test when this process has no CUDA device."""
    marked = request.node.get_closest_marker("gpu")
    if marked is not None and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")


@pytest.fixture(params=["uniform", "refined"])
def cartesian_grid(request: pytest.FixtureRequest) -> AxisProjectedGrid:
    """Uniform column, or the same column with one central refinement.

    Parameters
    ----------
    request : pytest.FixtureRequest
        ``uniform`` or ``refined``.

    Returns
    -------
    AxisProjectedGrid
        Float64 grid on CPU.
    """
    if request.param == "refined":
        return refined_grid()
    return make_grid((4, 4, 1))
