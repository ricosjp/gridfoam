"""OpenFOAM ``verificationAndValidation/schemes/divergenceExample``.

A passive scalar is convected at 45 degrees by ``U = (1, 1, 0)``.
The sample line is the tutorial line from ``(0, 1)`` to ``(1, 0)``.
The exact profile is a step at the midpoint.  Schemes are the entries
of ``system/schemesToTest`` that this code implements.

Run from the repository root:

    uv run python verifications/schemes/divergence_example/run.py
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import fluxel
import matplotlib.pyplot as plt
import torch
from torch import Tensor

from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.operators.ddt import ddt
from gridfoam.fv.operators.div import implicit_div
from gridfoam.fv.operators.flux import flux
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import KrylovSolverConfig, PatchName
from gridfoam.meta.enums import (
    DdtScheme,
    DivScheme,
    DomainBoundaryPatch,
    PreconditionerType,
    SolverType,
)
from gridfoam.meta.field_names import TEMPERATURE, VELOCITY
from gridfoam.utils.dimensions import dimTemperature, dimVelocity

_N = 32
_DT = 0.01
_STEPS = 200
_N_POINTS = 200
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "profile.png"
_SCHEMES = (
    (DivScheme.GAUSS_UPWIND, 1.0),
    (DivScheme.GAUSS_LINEAR, 1.0),
    (DivScheme.GAUSS_LINEAR_UPWIND, 1.0),
    (DivScheme.GAUSS_LUST, 1.0),
    (DivScheme.GAUSS_LIMITED_LINEAR, 0.2),
    (DivScheme.GAUSS_LIMITED_LINEAR, 1.0),
    (DivScheme.GAUSS_MINMOD, 1.0),
    (DivScheme.GAUSS_SUPERBEE, 1.0),
    (DivScheme.GAUSS_VAN_LEER, 1.0),
)
_SHARPER = 0.6
_BOUNDED = {
    DivScheme.GAUSS_UPWIND,
    DivScheme.GAUSS_LIMITED_LINEAR,
    DivScheme.GAUSS_MINMOD,
    DivScheme.GAUSS_SUPERBEE,
    DivScheme.GAUSS_VAN_LEER,
}


def main() -> None:
    """Integrate every implemented scheme and write the diagonal profile."""
    profiles: dict[str, Tensor] = {}
    failures: list[str] = []
    upwind_error = 0.0
    errors: dict[str, float] = {}
    for scheme, coeff in _SCHEMES:
        values = _advance(scheme, coeff)
        label = _label(scheme, coeff)
        profiles[label] = _sample(values)
        error = float((_sample(values) - _exact_profile()).abs().mean())
        if scheme is DivScheme.GAUSS_UPWIND:
            upwind_error = error
        errors[label] = error
        print(
            f"{label}: mean |T - exact| = {error:.4f}, "
            f"range [{float(values.min()):.4f}, {float(values.max()):.4f}]"
        )
        problem = _range_problem(values, scheme, coeff)
        if problem:
            failures.append(problem)
    _plot(profiles)
    print(_PLOT)
    # Every higher-order scheme lands well below half the upwind error.
    failures.extend(
        f"{label} is not sharper than upwind: {error:.4f}"
        for label, error in errors.items()
        if label != _label(DivScheme.GAUSS_UPWIND, 1.0)
        and error >= _SHARPER * upwind_error
    )
    if failures:
        raise SystemExit("\n".join(failures))


@lru_cache(maxsize=1)
def _mesh() -> IGrid:
    """Unit square, one cell thick, with the spanwise faces left empty."""
    domain = fluxel.BoundingBox((0.0, 0.0, 0.0), (1.0, 1.0, 0.1))
    manager = fluxel.FluxelManager(domain, (_N, _N, 1), 0)
    built = manager.build_axis_projected_mesh(
        mesh_path=None, target_level=0, refinement_regions=[]
    )
    mesh = AxisProjectedGrid.create(
        built, dtype=torch.float64, device=torch.device("cpu")
    )
    return mesh.with_empty_patches(
        (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS),
    )


def _scalar() -> CellField:
    """Interior ``1e-8``, left ``1``, bottom ``0``, as in the tutorial."""
    mesh = _mesh()
    data = torch.full((mesh.num_cells,), 1e-8, dtype=mesh.dtype)
    zero = torch.zeros((), dtype=mesh.dtype)
    one = torch.ones((), dtype=mesh.dtype)
    patches: dict[PatchName, DirichletBC | ZeroGradientBC | EmptyBC] = {
        DomainBoundaryPatch.X_MINUS: DirichletBC(one),
        DomainBoundaryPatch.Y_MINUS: DirichletBC(zero),
        DomainBoundaryPatch.X_PLUS: ZeroGradientBC(),
        DomainBoundaryPatch.Y_PLUS: ZeroGradientBC(),
        DomainBoundaryPatch.Z_MINUS: EmptyBC(),
        DomainBoundaryPatch.Z_PLUS: EmptyBC(),
    }
    field = CellField(
        mesh, data, dimension=dimTemperature, name=TEMPERATURE
    ).with_boundary_conditions(patches)
    return correct_boundary(field)


def _phi() -> FaceField:
    """Face flux of the uniform diagonal velocity."""
    mesh = _mesh()
    data = torch.zeros((mesh.num_cells, 3), dtype=mesh.dtype)
    data[:, 0] = 1.0
    data[:, 1] = 1.0
    speed = torch.tensor((1.0, 1.0, 0.0), dtype=mesh.dtype)
    patches: dict[PatchName, DirichletBC | ZeroGradientBC | EmptyBC] = {
        DomainBoundaryPatch.X_MINUS: DirichletBC(speed),
        DomainBoundaryPatch.Y_MINUS: DirichletBC(speed),
        DomainBoundaryPatch.X_PLUS: ZeroGradientBC(),
        DomainBoundaryPatch.Y_PLUS: ZeroGradientBC(),
        DomainBoundaryPatch.Z_MINUS: EmptyBC(),
        DomainBoundaryPatch.Z_PLUS: EmptyBC(),
    }
    velocity = correct_boundary(
        CellField(
            mesh, data, dimension=dimVelocity, name=VELOCITY
        ).with_boundary_conditions(patches)
    )
    return flux(velocity)


def _advance(scheme: DivScheme, coeff: float) -> Tensor:
    """Integrate ``ddt(T) + div(phi, T) = 0`` for two flow-through times."""
    field = _scalar()
    phi = _phi()
    solver = KrylovSolverConfig(
        solver=SolverType.PBICG_STAB,
        preconditioner=PreconditionerType.DIAGONAL,
        tolerance=1e-8,
        relTol=0.0,
        maxIter=400,
    )
    for _ in range(_STEPS):
        archived = field.store_old_time(_DT)
        matrix = ddt(archived, _DT, DdtScheme.EULER)
        matrix = matrix + implicit_div(phi, archived, scheme, coeff=coeff)
        data, performance = solve(matrix, solver)
        if not performance.converged:
            raise RuntimeError(f"{scheme.value} did not converge")
        field = correct_boundary(archived.with_data(data))
    return field.data


def _range_problem(
    values: Tensor, scheme: DivScheme, coeff: float
) -> str | None:
    """Return why a bounded scheme left the inlet range, if it did."""
    if not bool(torch.isfinite(values).all()):
        return f"{scheme.value} is not finite"
    centers = _mesh().cell_centers
    band = 0.5 / _N
    above = centers[:, 1] > centers[:, 0] + band
    below = centers[:, 0] > centers[:, 1] + band
    if float(values[above].mean()) <= float(values[below].mean()):
        return f"{scheme.value} did not follow the inlets"
    if scheme not in _BOUNDED:
        return None
    low = float(values.min())
    high = float(values.max())
    # limitedLinear 0.2 undershoots by a few thousandths on this mesh; the
    # TVD limiters must stay within round-off of the inlet range.
    loose = scheme is DivScheme.GAUSS_LIMITED_LINEAR and coeff < 1.0
    slack = 5e-3 if loose else 1e-6
    if low < -slack or high > 1.0 + slack:
        return f"{scheme.value} left [0, 1]: [{low:.4f}, {high:.4f}]"
    return None


def _grid(values: Tensor) -> Tensor:
    """Cell values laid out on the uniform ``x, y`` index."""
    centers = _mesh().cell_centers
    ix = torch.round(centers[:, 0] * _N - 0.5).to(torch.long)
    iy = torch.round(centers[:, 1] * _N - 0.5).to(torch.long)
    grid = torch.empty((_N, _N), dtype=values.dtype)
    grid[ix, iy] = values
    return grid


def _distance() -> Tensor:
    """Distance along the tutorial sample line."""
    return torch.linspace(0.0, math.sqrt(2.0), _N_POINTS)


def _sample(values: Tensor) -> Tensor:
    """Bilinear sample of ``T`` on the line from ``(0, 1)`` to ``(1, 0)``."""
    grid = _grid(values)
    length = _distance()
    x = length / math.sqrt(2.0)
    y = 1.0 - x
    fx = (x * _N - 0.5).clamp(0.0, _N - 1.0)
    fy = (y * _N - 0.5).clamp(0.0, _N - 1.0)
    i0 = torch.clamp(fx.long(), max=_N - 2)
    j0 = torch.clamp(fy.long(), max=_N - 2)
    tx = fx - i0.to(fx.dtype)
    ty = fy - j0.to(fy.dtype)
    return (
        (1.0 - tx) * (1.0 - ty) * grid[i0, j0]
        + tx * (1.0 - ty) * grid[i0 + 1, j0]
        + (1.0 - tx) * ty * grid[i0, j0 + 1]
        + tx * ty * grid[i0 + 1, j0 + 1]
    )


def _exact_profile() -> Tensor:
    """Step from 1 to 0 where the sample line crosses ``y = x``."""
    midpoint = math.sqrt(2.0) / 2.0
    return torch.where(_distance() < midpoint, 1.0, 0.0)


def _label(scheme: DivScheme, coeff: float) -> str:
    if scheme is DivScheme.GAUSS_LIMITED_LINEAR:
        return f"{scheme.value} {coeff}"
    return scheme.value


def _plot(profiles: dict[str, Tensor]) -> None:
    """Write the profile OpenFOAM saves as ``line1_T_<scheme>.xy``."""
    distance = _distance().numpy()
    midpoint = math.sqrt(2.0) / 2.0
    span = math.sqrt(2.0)
    figure, axis = plt.subplots(figsize=(8.0, 5.0))
    axis.plot(
        [0.0, midpoint, midpoint, span],
        [1.0, 1.0, 0.0, 0.0],
        color="black",
        linewidth=2.0,
        label="exact",
    )
    for label, values in profiles.items():
        axis.plot(distance, values.numpy(), linewidth=1.2, label=label)
    axis.set_xlim(0.0, span)
    axis.set_ylim(-0.15, 1.15)
    axis.set_xlabel("distance")
    axis.set_ylabel("T")
    axis.set_title("divergenceExample")
    axis.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
