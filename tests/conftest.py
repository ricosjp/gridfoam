"""Fixtures shared by unit and integration tests."""

from __future__ import annotations

from collections.abc import Iterator

import jaxtyping
import pytest
import torch

from gridfoam.runtime_config import (
    install_runtime_type_checks,
    runtime_type_checks_enabled,
)

# jaxtyping instruments only modules imported after the hook, so it is
# installed before any other gridfoam import. ``make cpu-test`` sets
# GRIDFOAM_RUNTIME_TYPE_CHECKS=1; a plain ``pytest`` run skips the checks,
# which make iteration-heavy tests several times slower.
if runtime_type_checks_enabled(default=False):
    install_runtime_type_checks()

from gridfoam.core.grid.axis_projected import AxisProjectedGrid  # noqa: E402
from tests.helpers.grids import make_grid, refined_grid  # noqa: E402


def pytest_configure(config: pytest.Config) -> None:
    """Register the GPU and untyped-input markers."""
    config.addinivalue_line(
        "markers",
        "gpu: test places tensors on CUDA",
    )
    config.addinivalue_line(
        "markers",
        "untyped_input: test passes ill-typed values to reach a runtime "
        "guard, so runtime type checks are off for it",
    )


@pytest.fixture(autouse=True)
def _untyped_input(request: pytest.FixtureRequest) -> Iterator[None]:
    """Turn runtime type checks off for an ``untyped_input`` test."""
    if request.node.get_closest_marker("untyped_input") is None:
        yield
        return
    previous = jaxtyping.config.jaxtyping_disable
    jaxtyping.config.update("jaxtyping_disable", True)
    try:
        yield
    finally:
        jaxtyping.config.update("jaxtyping_disable", previous)


@pytest.fixture(autouse=True)
def _skip_gpu_without_cuda(request: pytest.FixtureRequest) -> None:
    """Skip a ``gpu`` test when this process has no CUDA device."""
    marked = request.node.get_closest_marker("gpu")
    if marked is not None and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")


@pytest.fixture
def grid() -> AxisProjectedGrid:
    """Fresh uniform grid for tests independent of refinement."""
    return make_grid()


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
    return make_grid()
