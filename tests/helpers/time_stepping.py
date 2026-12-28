"""Time integration checks shared by the coupled and scalar runner cases."""

from itertools import pairwise
from typing import Any

import torch
from torch import Tensor

DELTA_T = 0.01
STEPS = 3
OFF_CENTER = 0.9


def converge_solvers(data: dict[str, Any]) -> dict[str, Any]:
    """Tighten every linear solve so summation order has negligible impact."""
    for solver in data["simulator"]["fvSolution"]["solvers"].values():
        solver["tolerance"] = 1e-12
        solver["relTol"] = 0.0
    return data


def crank_nicolson_rate(samples: list[Tensor]) -> Tensor:
    """Recover the derivative from successive observed states.

    The first interval is Euler. On later intervals the average of the
    two endpoint rates, with weights 1 and OFF_CENTER for the new and old
    rates, must reproduce the observed change.
    """
    rate = torch.zeros_like(samples[0])
    for i, (old, new) in enumerate(pairwise(samples)):
        average = (new - old) / DELTA_T
        rate = average if i == 0 else average + OFF_CENTER * (average - rate)
    return rate
