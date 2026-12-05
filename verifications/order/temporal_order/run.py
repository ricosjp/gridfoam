"""Observed temporal order of ``Euler``, ``backward`` and ``CrankNicolson``.

``dT/dt = d^2 T/dx^2`` on ``x in [0, 1]`` with ``T = 0`` at both ends and
``T(x, 0) = sin(pi x)``.  The reference is the exact solution of the
*spatially discrete* system, ``T(t) = expm(t V^-1 L) T0``, built from the
assembled Laplacian.  The spatial error therefore cancels and the
remaining error is the time-integration error alone.  Halving ``dt``
must divide it by ``2`` for Euler and by ``4`` for the second-order
schemes.

Run from the repository root:

    uv run python verifications/order/temporal_order/run.py
"""

from __future__ import annotations

import math
from pathlib import Path

import fluxel
import matplotlib.pyplot as plt
import torch
from torch import Tensor

from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.operators.ddt import CrankNicolsonMemory, ddt
from gridfoam.fv.operators.laplacian import laplacian
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import KrylovSolverConfig, PatchName
from gridfoam.meta.enums import (
    DdtScheme,
    DomainBoundaryPatch,
    LaplacianScheme,
    PreconditionerType,
    SolverType,
)
from gridfoam.meta.field_names import TEMPERATURE
from gridfoam.utils.dimensions import dimTemperature

_N = 32
_T_END = 0.1
_STEPS = (10, 20, 40, 80, 160)
_LAPLACIAN = LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL
_EMPTY = (
    DomainBoundaryPatch.Y_MINUS,
    DomainBoundaryPatch.Y_PLUS,
    DomainBoundaryPatch.Z_MINUS,
    DomainBoundaryPatch.Z_PLUS,
)
# Scheme, formal order, smallest accepted order on the two finest pairs.
_SCHEMES = (
    (DdtScheme.EULER, 1, 0.95),
    (DdtScheme.BACKWARD, 2, 1.9),
    (DdtScheme.CRANK_NICOLSON, 2, 1.9),
)
_SOLVER = KrylovSolverConfig(
    solver=SolverType.PCG,
    preconditioner=PreconditionerType.DIAGONAL,
    tolerance=1e-14,
    relTol=0.0,
    maxIter=500,
)
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "convergence.png"


def main() -> None:
    """March every scheme at each step size and check the slopes."""
    field = _initial()
    reference = _semi_discrete_reference(field)
    errors: dict[DdtScheme, list[float]] = {}
    failed = []
    for scheme, formal, minimum in _SCHEMES:
        errors[scheme] = [
            float((values - reference).abs().max())
            for values in (_march(scheme, steps) for steps in _STEPS)
        ]
        orders = _orders(errors[scheme])
        print(
            f"{scheme.value:>14}: "
            + "  ".join(f"{error:.3e}" for error in errors[scheme])
            + "  orders "
            + " ".join(f"{order:.2f}" for order in orders)
            + f"  (formal {formal})"
        )
        if min(orders[-2:]) < minimum:
            failed.append(scheme.value)
    if failed:
        raise SystemExit(
            "temporal order below the formal order: " + ", ".join(failed)
        )
    _plot(errors)
    print(_PLOT)


def _mesh() -> IGrid:
    """Uniform rod of ``_N`` cells; the transverse patches are empty."""
    domain = fluxel.BoundingBox((0.0, 0.0, 0.0), (1.0, 0.1, 0.1))
    manager = fluxel.FluxelManager(domain, (_N, 1, 1), 0)
    built = manager.build_axis_projected_mesh(
        mesh_path=None, target_level=0, refinement_regions=[]
    )
    mesh = AxisProjectedGrid.create(
        built, dtype=torch.float64, device=torch.device("cpu")
    )
    return mesh.with_empty_patches(_EMPTY)


_GRID = _mesh()


def _initial() -> CellField:
    """``sin(pi x)`` with zero ends."""
    zero = torch.zeros((), dtype=_GRID.dtype)
    patches: dict[PatchName, DirichletBC | EmptyBC] = {
        DomainBoundaryPatch.X_MINUS: DirichletBC(zero),
        DomainBoundaryPatch.X_PLUS: DirichletBC(zero),
        **{patch: EmptyBC() for patch in _EMPTY},
    }
    data = torch.sin(math.pi * _GRID.cell_centers[:, 0])
    field = CellField(
        _GRID, data, dimension=dimTemperature, name=TEMPERATURE
    ).with_boundary_conditions(patches)
    return correct_boundary(field)


def _semi_discrete_reference(field: CellField) -> Tensor:
    """``expm(t_end V^-1 L) T0`` for the assembled Laplacian ``L``.

    The boundary values are zero, so the matrix action ``L x - b`` is
    linear in ``x`` and its columns are the actions on unit vectors.
    """
    matrix = laplacian(1.0, field, _LAPLACIAN)
    identity = torch.eye(_GRID.num_cells, dtype=_GRID.dtype)
    columns = [matrix.multiply(unit) - matrix.source for unit in identity]
    operator = torch.stack(columns, dim=1) / _GRID.cell_volumes[:, None]
    return torch.linalg.matrix_exp(_T_END * operator) @ field.data


def _march(scheme: DdtScheme, steps: int) -> Tensor:
    """Advance ``ddt(T) - laplacian(T) = 0`` to ``_T_END`` in ``steps``."""
    dt = _T_END / steps
    field = _initial()
    memory = (
        CrankNicolsonMemory() if scheme is DdtScheme.CRANK_NICOLSON else None
    )
    levels = 1 if scheme is DdtScheme.EULER else 2
    for step in range(steps):
        field = field.store_old_time(dt, levels=levels)
        if memory is not None:
            memory = memory.advance(field, 1.0)
        matrix = ddt(field, dt, scheme, memory=memory) - laplacian(
            1.0, field, _LAPLACIAN
        )
        data, performance = solve(matrix, _SOLVER)
        if not performance.converged:
            raise RuntimeError(f"{scheme.value} did not converge at {step}")
        field = correct_boundary(field.with_data(data))
    return field.data


def _orders(errors: list[float]) -> list[float]:
    """``log2(e_coarse / e_fine)`` for each successive halving of ``dt``."""
    return [
        math.log2(coarse / fine)
        for coarse, fine in zip(errors, errors[1:], strict=False)
    ]


def _plot(errors: dict[DdtScheme, list[float]]) -> None:
    """Error against ``dt`` on log axes, with slope-1 and slope-2 guides."""
    steps = torch.tensor(_STEPS, dtype=torch.float64)
    dts = (_T_END / steps).numpy()
    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    markers = {"Euler": "o", "backward": "s", "CrankNicolson": "^"}
    for scheme, values in errors.items():
        axis.loglog(
            dts,
            values,
            marker=markers[scheme.value],
            label=scheme.value,
        )
    for order, anchor in ((1, errors[DdtScheme.EULER][0]), (2, None)):
        start = anchor if anchor is not None else errors[DdtScheme.BACKWARD][0]
        guide = start * 1.6 * (dts / dts[0]) ** order
        axis.loglog(
            dts,
            guide,
            color="grey",
            linestyle="--" if order == 1 else ":",
            linewidth=1.0,
            label=f"slope {order}",
        )
    axis.set_xlabel("time step dt")
    axis.set_ylabel("max |T - T_semi-discrete| at t = 0.1")
    axis.set_title(f"Temporal convergence, {_N} cells")
    axis.legend(loc="best")
    axis.grid(True, which="both", alpha=0.3)
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
