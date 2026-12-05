"""OpenFOAM ``verificationAndValidation/schemes/weightedFluxExample``.

Steady conduction along ``z`` through two diffusivities, ``1e6`` below
``z = 0`` and ``1`` above it.  The figures follow ``plot`` in that
tutorial: temperature against the analytical profile, and the ``z``
component of ``DT * grad(T)``.

``Gauss weightedFlux DT`` is not implemented, so the third heat-flux
curve of the tutorial is absent.

Run from the repository root:

    uv run python verifications/schemes/weighted_flux_example/run.py
"""

from __future__ import annotations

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
from gridfoam.core.fields import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.operators.grad import grad
from gridfoam.fv.operators.laplacian import laplacian
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import KrylovSolverConfig, PatchName
from gridfoam.meta.enums import (
    DomainBoundaryPatch,
    GradScheme,
    LaplacianScheme,
    PreconditionerType,
    SolverType,
)
from gridfoam.meta.field_names import TEMPERATURE, FieldName
from gridfoam.utils.dimensions import dimTemperature, dimViscosity

_NZ = 100
_S1 = 1.0
_S2 = 1.0e6
_HERE = Path(__file__).resolve().parent
_PLOTS = _HERE / "plots"
_SCHEMES = (
    ("linear interpolation", LaplacianScheme.GAUSS_LINEAR_CORRECTED),
    ("harmonic interpolation", LaplacianScheme.GAUSS_HARMONIC_CORRECTED),
)


def main() -> None:
    """Solve both interpolations and write the two tutorial figures."""
    temperature: dict[str, tuple[Tensor, Tensor]] = {}
    heat_flux: dict[str, tuple[Tensor, Tensor]] = {}
    errors: dict[str, float] = {}
    flux_errors: dict[str, float] = {}
    worst: dict[str, float] = {}
    for label, scheme in _SCHEMES:
        z_coord, values, flux_z = _solve(scheme)
        temperature[label] = (z_coord, values)
        heat_flux[label] = (z_coord, flux_z)
        gap = values - _analytical_temperature(z_coord)
        errors[label] = float(gap.abs().mean())
        worst[label] = float(gap.abs().max())
        expected = _analytical_flux()
        flux_errors[label] = float((flux_z - expected).abs().mean())
        print(
            f"{label}: |T| = {errors[label]:.3e}, "
            f"|flux| = {flux_errors[label]:.3e}"
        )
    linear = "linear interpolation"
    harmonic = "harmonic interpolation"
    if errors[harmonic] >= errors[linear]:
        raise SystemExit("harmonic is not closer to the analytical temperature")
    # The interface face lies midway between two centres, so harmonic
    # interpolation reproduces the piecewise-linear profile; what is left
    # is the linear-solver tolerance against the 1e6 contrast (~3e-6).
    if worst[harmonic] > 1e-5:
        raise SystemExit(
            f"harmonic misses the analytical temperature: {worst[harmonic]:.2e}"
        )
    # A Gauss linear gradient does not recover the continuous flux.
    # The tutorial's third curve, ``Gauss weightedFlux DT``, does.
    _plot_temperature(temperature)
    _plot_heat_flux(heat_flux)
    print(_PLOTS / "Tprofile.png")
    print(_PLOTS / "heatFlux.png")


@lru_cache(maxsize=1)
def _mesh() -> IGrid:
    """One-cell column from ``z = -1`` to ``z = 1``. Sides are empty."""
    domain = fluxel.BoundingBox((-0.5, -0.5, -1.0), (0.5, 0.5, 1.0))
    manager = fluxel.FluxelManager(domain, (1, 1, _NZ), 0)
    built = manager.build_axis_projected_mesh(
        mesh_path=None, target_level=0, refinement_regions=[]
    )
    mesh = AxisProjectedGrid.create(
        built, dtype=torch.float64, device=torch.device("cpu")
    )
    return mesh.with_empty_patches(
        (
            DomainBoundaryPatch.X_MINUS,
            DomainBoundaryPatch.X_PLUS,
            DomainBoundaryPatch.Y_MINUS,
            DomainBoundaryPatch.Y_PLUS,
        ),
    )


def _diffusivity() -> CellField:
    """``1e6`` for ``z < 0`` and ``1`` above, as ``setFields`` does."""
    mesh = _mesh()
    data = torch.where(
        mesh.cell_centers[:, 2] < 0.0,
        torch.full((mesh.num_cells,), _S2, dtype=mesh.dtype),
        torch.full((mesh.num_cells,), _S1, dtype=mesh.dtype),
    )
    patches: dict[PatchName, ZeroGradientBC | EmptyBC] = {
        DomainBoundaryPatch.Z_MINUS: ZeroGradientBC(),
        DomainBoundaryPatch.Z_PLUS: ZeroGradientBC(),
        DomainBoundaryPatch.X_MINUS: EmptyBC(),
        DomainBoundaryPatch.X_PLUS: EmptyBC(),
        DomainBoundaryPatch.Y_MINUS: EmptyBC(),
        DomainBoundaryPatch.Y_PLUS: EmptyBC(),
    }
    field = CellField(
        mesh, data, dimension=dimViscosity, name=FieldName("DT")
    ).with_boundary_conditions(patches)
    return correct_boundary(field)


def _temperature() -> CellField:
    """Bottom ``0``, top ``1``. The interior starts as a linear ramp."""
    mesh = _mesh()
    data = (mesh.cell_centers[:, 2] + 1.0) / 2.0
    zero = torch.zeros((), dtype=mesh.dtype)
    one = torch.ones((), dtype=mesh.dtype)
    patches: dict[PatchName, DirichletBC | EmptyBC] = {
        DomainBoundaryPatch.Z_MINUS: DirichletBC(zero),
        DomainBoundaryPatch.Z_PLUS: DirichletBC(one),
        DomainBoundaryPatch.X_MINUS: EmptyBC(),
        DomainBoundaryPatch.X_PLUS: EmptyBC(),
        DomainBoundaryPatch.Y_MINUS: EmptyBC(),
        DomainBoundaryPatch.Y_PLUS: EmptyBC(),
    }
    field = CellField(
        mesh, data, dimension=dimTemperature, name=TEMPERATURE
    ).with_boundary_conditions(patches)
    return correct_boundary(field)


def _solve(scheme: LaplacianScheme) -> tuple[Tensor, Tensor, Tensor]:
    """Steady ``laplacian(DT, T) = 0``. Returns ``z``, ``T`` and ``flux_z``."""
    gamma = _diffusivity()
    field = _temperature()
    matrix = laplacian(gamma, field, scheme)
    solver = KrylovSolverConfig(
        solver=SolverType.PCG,
        preconditioner=PreconditionerType.DIAGONAL,
        tolerance=1e-12,
        relTol=0.0,
        maxIter=500,
    )
    data, performance = solve(matrix, solver, psi=field.data)
    if not performance.converged:
        raise RuntimeError(f"{scheme.value} did not converge")
    solved = correct_boundary(field.with_data(data))
    order = torch.argsort(solved.grid.cell_centers[:, 2])
    z_coord = solved.grid.cell_centers[order, 2]
    values = solved.data[order]
    gradient = grad(solved, GradScheme.GAUSS_LINEAR)
    flux_z = (gamma.data * gradient[:, 2])[order]
    return z_coord, values, flux_z


def _analytical_temperature(z_coord: Tensor) -> Tensor:
    """Piecewise linear profile used by the tutorial ``gnuplot`` script."""
    lower = _S1 / (_S1 + _S2) + _S1 * z_coord / (_S1 + _S2)
    upper = _S1 / (_S1 + _S2) + _S2 * z_coord / (_S1 + _S2)
    return torch.where(z_coord <= 0.0, lower, upper)


def _analytical_flux() -> float:
    """Constant ``DT dT/dz`` of that profile."""
    return _S2 / (_S1 + _S2)


def _plot_temperature(series: dict[str, tuple[Tensor, Tensor]]) -> None:
    """``Tprofile.png``: log temperature against the analytical line."""
    z_line = torch.linspace(-1.0, 1.0, 400)
    analytical = _analytical_temperature(z_line)
    figure, axis = plt.subplots(figsize=(8.0, 6.0))
    axis.plot(
        z_line.numpy(),
        analytical.numpy(),
        color="black",
        linewidth=1.5,
        label="analytical solution",
    )
    for label, (z_coord, values) in series.items():
        shown = torch.clamp(values, min=1e-12)
        axis.plot(
            z_coord.numpy(),
            shown.numpy(),
            marker="o",
            linestyle="none",
            label=label,
        )
    axis.set_yscale("log")
    axis.set_xlabel("z")
    axis.set_ylabel("Temperature")
    axis.set_title("Temperature profile")
    axis.legend(loc="lower right")
    figure.tight_layout()
    _PLOTS.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOTS / "Tprofile.png", dpi=120)
    plt.close(figure)


def _plot_heat_flux(series: dict[str, tuple[Tensor, Tensor]]) -> None:
    """``heatFlux.png``: ``z`` component of ``DT * grad(T)``."""
    figure, axis = plt.subplots(figsize=(8.0, 6.0))
    axis.axhline(
        _analytical_flux(),
        color="black",
        linewidth=1.5,
        label="analytical flux",
    )
    for label, (z_coord, flux_z) in series.items():
        positive = torch.clamp(flux_z, min=1e-30)
        axis.plot(
            z_coord.numpy(),
            positive.numpy(),
            marker="o",
            linestyle="none",
            label=label,
        )
    axis.set_yscale("log")
    axis.set_xlabel("z")
    axis.set_ylabel("flux_z")
    axis.set_title("Heat Flux (weightedFlux grad is not implemented)")
    axis.legend(loc="best", fontsize=8)
    figure.tight_layout()
    _PLOTS.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOTS / "heatFlux.png", dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
