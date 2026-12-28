"""Field statistics for the three-step runner regression cases."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import field_name
from gridfoam.runner.runner import Runner

DELTA_T = 0.01
STEPS = 3


def converge_solvers(data: dict[str, Any]) -> dict[str, Any]:
    """Tighten every linear solve so summation order has negligible impact."""
    for solver in data["simulator"]["fvSolution"]["solvers"].values():
        solver["tolerance"] = 1e-12
        solver["relTol"] = 0.0
    return data


def assert_recorded_fields(
    data: dict[str, Any], expected: Mapping[str, tuple[float, float]]
) -> None:
    """Compare sums and sums of squares without rounding to float32."""
    case = Runner.from_config(GridfoamConfig.model_validate(data)).prepare()
    for index in range(1, STEPS + 1):
        case.step(index, index * DELTA_T, DELTA_T, DELTA_T)
    for name, reference in expected.items():
        values = case.fields[field_name(name)].data
        actual = torch.stack((values.sum(), (values**2).sum()))
        torch.testing.assert_close(
            actual.to(torch.float64),
            torch.tensor(reference, dtype=torch.float64),
            rtol=1e-8,
            atol=1e-12,
            msg=lambda detail, field=name: f"{field}: {detail}",
        )
