"""Slip channel with a refined centre, shared by mesh and output tests."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.config.mesh import RefinementRegionConfig

type CaseFactory = Callable[..., GridfoamConfig]


@pytest.fixture
def refined_flow_case(flow_case: CaseFactory) -> CaseFactory:
    """Build the slip channel with its centre refined once.

    The refinement box spans the whole thickness of the one-cell-thick
    channel, so the case mesh collapses the split stacks into one layer.

    Parameters
    ----------
    flow_case : callable
        Slip-channel factory from ``tests/integration/conftest.py``.

    Returns
    -------
    callable
        ``refined_flow_case(**options) -> GridfoamConfig`` with the
        keyword arguments of ``flow_case``.
    """

    def build(**options: object) -> GridfoamConfig:
        config = flow_case(**options)
        region = RefinementRegionConfig(
            min=(0.25, 0.25, 0.0), max=(0.75, 0.75, 0.1), level=1
        )
        fluxel = config.fluxel.model_copy(
            update={"target_level": 1, "refinement_regions": [region]}
        )
        return config.model_copy(update={"fluxel": fluxel})

    return build
