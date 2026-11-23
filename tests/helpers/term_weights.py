"""Check that term weights split an equation without a remainder.

Scaling every term of one equation by the same factor leaves its solution
unchanged, so the weight sensitivities of that equation sum to zero.  A
part of the discretisation left outside every named term (a deferred
correction, a relaxation or wall-cell row assembled after the weights)
breaks the sum.  Moving a part from one term to another keeps the sum,
so this check does not tell which term a part belongs to.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor

from gridfoam.meta.enums import EquationName
from gridfoam.meta.term_names import TermName

type Weights = dict[tuple[EquationName, TermName], Tensor]


def unit_weights(equation: EquationName, names: Iterable[TermName]) -> Weights:
    """Weight one for every term, tracked by autograd."""
    return {
        (equation, name): torch.ones(
            (), dtype=torch.float64, requires_grad=True
        )
        for name in sorted(names)
    }


def assert_weights_partition(
    weights: Weights, solved: Iterable[Tensor]
) -> None:
    """Weight sensitivities of a random probe of ``solved`` sum to zero.

    At least two terms must have a nonzero sensitivity, so the check
    cannot pass by every term being inactive.
    """
    generator = torch.Generator().manual_seed(0)
    objective = sum(
        (
            torch.sum(
                data
                * torch.rand(data.shape, generator=generator, dtype=data.dtype)
            )
            for data in solved
        ),
        start=torch.zeros((), dtype=torch.float64),
    )
    grads = torch.autograd.grad(
        objective, list(weights.values()), allow_unused=True
    )
    sensitivities = {
        name: 0.0 if grad is None else float(grad)
        for (_, name), grad in zip(weights, grads, strict=True)
    }
    scale = sum(abs(value) for value in sensitivities.values())
    assert sum(value != 0.0 for value in sensitivities.values()) >= 2
    assert abs(sum(sensitivities.values())) <= 1e-8 * scale, sensitivities
