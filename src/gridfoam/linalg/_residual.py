"""Normalize cell residuals and pass one vector per solve to the monitor."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.core.grid.components import CellComponents
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.performance import (
    NORM_SMALL,
    ResidualMonitor,
    ScalarPerformance,
)
from gridfoam.meta.config.fvsolution import SolverControlsBase
from gridfoam.meta.enums import NormType


def magnitude(
    values: Float[Tensor, " C"],
    norm: NormType,
    groups: CellComponents | None = None,
) -> Float[Tensor, " R"]:
    """Reduce a cell vector over each group or over the whole system."""
    if groups is None:
        match norm:
            case NormType.L_1:
                total = values.abs().sum(dim=0, keepdim=True)
            case NormType.L_2:
                total = torch.dot(values, values).sqrt().reshape(1)
            case NormType.L_inf:
                total = values.abs().amax(dim=0, keepdim=True)
        # Preserve the precision of the original scalar division for float32.
        return total.double()

    zeros = values.new_zeros(groups.first.shape)
    ids = groups.labels
    match norm:
        case NormType.L_1:
            return zeros.index_add(0, ids, values.abs())
        case NormType.L_2:
            return zeros.index_add(0, ids, values.square()).sqrt()
        case NormType.L_inf:
            return zeros.scatter_reduce(0, ids, values.abs(), "amax")


@dataclass(frozen=True, eq=False)
class ResidualNorm:
    """OpenFOAM normalization for the full system and its fluid regions.

    Krylov pivots use ``system_factor`` for the whole matrix. The stopping
    test uses one denominator per region. A single region spans the whole
    system, so its reductions need no cell grouping.

    Each denominator is the sum of the magnitudes of ``A psi`` and the
    source relative to the row sums times the mean of ``psi``. The
    ``NORM_SMALL`` floor keeps a zero system finite.
    """

    norm: NormType
    system_factor: float
    denominators: Float[Tensor, " R"]
    groups: CellComponents | None

    @classmethod
    def prepare(
        cls,
        norm: NormType,
        system: LduSystem,
        psi: Tensor,
        source: Tensor,
        product: Tensor,
        regions: CellComponents | None,
    ) -> ResidualNorm:
        """Share the row sums and reuse the global factor for one region."""
        with torch.no_grad():
            row_sums = system.sum_a()

            def denominators(
                mean: Tensor, groups: CellComponents | None
            ) -> Tensor:
                reference = row_sums * mean
                return (
                    magnitude(product - reference, norm, groups)
                    + magnitude(source - reference, norm, groups)
                    + NORM_SMALL
                )

            whole = denominators(psi.mean(), None)
            system_factor = float(whole.item())
            if regions is None or regions.first.numel() == 1:
                return cls(norm, system_factor, whole, None)

            means = psi.new_zeros(regions.first.shape).scatter_reduce(
                0, regions.labels, psi, "mean", include_self=False
            )
            local = denominators(means[regions.labels], regions)
            return cls(norm, system_factor, local, regions)

    def normalize(self, residual: Tensor) -> Float[Tensor, " R"]:
        """Return detached normalized residuals on the solver device."""
        return (
            magnitude(residual.detach(), self.norm, self.groups)
            / self.denominators
        )


@dataclass(frozen=True, eq=False)
class ResidualCheck:
    """Keep the differentiable residual separate from the stopping test."""

    residual: Tensor
    _norm: ResidualNorm
    _monitor: ResidualMonitor

    @property
    def system_factor(self) -> float:
        """Whole-system scale for Krylov pivots, independent of connectivity."""
        return self._norm.system_factor

    @classmethod
    def prepare(
        cls,
        config: SolverControlsBase,
        system: LduSystem,
        psi: Tensor,
        source: Tensor,
        regions: CellComponents | None,
    ) -> ResidualCheck:
        """Compute the initial product once, before any solver sweeps."""
        product = system.amul(psi)
        residual = source - product
        norm = ResidualNorm.prepare(
            config.norm_type, system, psi, source, product, regions
        )
        monitor = ResidualMonitor(
            norm.normalize(residual),
            config.tolerance,
            config.rel_tol,
            config.min_iter,
            report_regions=regions is not None,
        )
        return cls(residual, norm, monitor)

    def start(self) -> ScalarPerformance:
        """Record the initial residual before the first iteration."""
        return self._monitor.start()

    def update(self, residual: Tensor, iterations: int) -> ScalarPerformance:
        """Check and record the normalized residual of each region."""
        return self._monitor.update(self._norm.normalize(residual), iterations)

    def stops(self, record: ScalarPerformance) -> bool:
        """Respect the requested minimum iteration count."""
        return self._monitor.stops(record)
