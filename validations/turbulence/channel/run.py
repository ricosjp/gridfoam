"""Fully developed channel against Spalding's law of the wall.

OpenFOAM ``boundaryFoam/steadyBoundaryLayer`` drives a plane channel and
plots ``u+`` against Spalding's law for ``kEpsilon`` with
``nutkWallFunction``.  The same wall law is the check used by commercial
solvers.  The streamwise direction is ``empty``.  Fully developed flux
is zero, so the periodic direction of ``boundaryFoam`` does not enter
the equations.  The drive is the constant gradient ``u_tau^2 / delta``.
A 40-cell channel starts near ``y+ = 40`` and uses that wall function.
A 1600-cell channel starts near ``y+ = 1``. High-Re wall functions are
outside their range there, so that mesh is closed with
Spalart–Allmaras, which integrates through the viscous sublayer.

Run from the repository root:

    uv run python validations/turbulence/channel/run.py
"""

from __future__ import annotations

import math
from pathlib import Path

import fluxel
import matplotlib.pyplot as plt
import torch
from torch import Tensor

from gridfoam.algorithm.support.wall_distance import wall_distance
from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC, NoSlipBC
from gridfoam.boundary.conditions.interfaces import (
    BoundaryCondition,
    LocalBoundaryCondition,
)
from gridfoam.boundary.conditions.wall import (
    EpsilonWallFunctionBC,
    KqRWallFunctionBC,
    NutKWallFunctionBC,
)
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.equation.context import SolverContext
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.operators.laplacian import laplacian
from gridfoam.linalg.solve import solve
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import (
    FvSchemesConfig,
    FvSolutionConfig,
    KEpsilonTurbulence,
    KrylovSolverConfig,
    PatchName,
    SpalartAllmarasTurbulence,
    TurbulenceConfig,
)
from gridfoam.meta.enums import (
    DomainBoundaryPatch,
    LaplacianScheme,
    PreconditionerType,
    SolverType,
)
from gridfoam.meta.field_names import (
    EPSILON,
    NU,
    NU_TILDA,
    PHI,
    VELOCITY,
    FieldName,
    K,
)
from gridfoam.physics.turbulence.factory import make_turbulence
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.utils.dimensions import (
    dimTurbulentDissipationRate,
    dimTurbulentKineticEnergy,
    dimVelocity,
    dimViscosity,
    dimVolumetricFlux,
)

_N = 40
_FINE_N = 1600
_HEIGHT = 2.0
_HALF = 1.0
_NU = 1.0e-4
_UTAU = 0.16
_G = _UTAU**2 / _HALF
_KAPPA = 0.41
_E_COEFF = 9.8
_CMU = 0.09
_ITERS = 1500
_LOG_GAP = 1.25
_RELAX = 0.4
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "law.png"
_SCHEME = LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL
_EMPTY = (
    DomainBoundaryPatch.X_MINUS,
    DomainBoundaryPatch.X_PLUS,
    DomainBoundaryPatch.Z_MINUS,
    DomainBoundaryPatch.Z_PLUS,
)
_WALLS = (DomainBoundaryPatch.Y_MINUS, DomainBoundaryPatch.Y_PLUS)


def main() -> None:
    """Run the wall-function and the wall-resolved channel, then plot both.

    ``_N`` places the first cell centre near ``y+ = 40`` for
    ``nutkWallFunction``. ``_FINE_N`` places it near ``y+ = 1`` for
    Spalart–Allmaras.
    """
    cases = (
        # The wall-resolved SA column relaxes very slowly (change ~2e-5
        # after 6000 iterations, log gap drifting from 0.51 to 0.41), so it
        # stops at a looser velocity change than k-epsilon.
        ("k-epsilon, nutk", KEpsilonTurbulence(), _N, 1.0e-5),
        ("Spalart-Allmaras", SpalartAllmarasTurbulence(), _FINE_N, 5.0e-5),
    )
    profiles = []
    unconverged = []
    for label, model, n_cells, tolerance in cases:
        distance, speed, steps = _run(model, n_cells, tolerance)
        y_plus = distance * _UTAU / _NU
        u_plus = speed / _UTAU
        error = _log_error(y_plus, u_plus)
        first = float(y_plus.min())
        print(
            f"{label}, N={n_cells}: steps {steps}, "
            f"first y+ {first:.2f}, log-layer |u+| {error:.3f}"
        )
        profiles.append((label, n_cells, y_plus, u_plus, error))
        if steps >= _ITERS:
            unconverged.append(label)
    _plot(profiles)
    print(_PLOT)
    if unconverged:
        raise SystemExit(f"{', '.join(unconverged)} did not converge")
    if any(error > _LOG_GAP for _, _, _, _, error in profiles):
        raise SystemExit("channel profile left Spalding's law")


def _log_error(y_plus: Tensor, u_plus: Tensor) -> float:
    """Mean gap to Spalding on ``30 < y+ < 300``."""
    band = (y_plus > 30.0) & (y_plus < 300.0)
    if int(band.sum()) == 0:
        raise RuntimeError("no cell lies in the log layer")
    law = _spalding(y_plus[band])
    return float((u_plus[band] - law).abs().mean())


def _run(
    model: TurbulenceConfig, n_cells: int, tolerance: float
) -> tuple[Tensor, Tensor, int]:
    """March one uniform channel to a steady wall law."""
    mesh = _mesh(n_cells)
    distance = wall_distance(mesh, _WALLS)
    # A uniform start at the Spalding bulk speed, not the reference itself.
    reference = _spalding(distance * _UTAU / _NU) * _UTAU
    speed = torch.full_like(reference, float(reference.mean()))
    state = _initial(model, mesh, distance)
    phi = FaceField.zeros(mesh, dimVolumetricFlux, name=PHI)
    schemes = _schemes()
    solution = SolverProvider(_solution())
    transport = make_turbulence(model, SolverContext(schemes, solution))
    velocity = _vector(mesh, speed)
    steps = 0
    while steps < _ITERS:
        steps += 1
        state = transport.correct(velocity, phi, state)
        if state.nu_eff is None:
            raise RuntimeError("turbulence did not build nuEff")
        updated = _momentum(mesh, state.nu_eff, speed)
        change = float((updated - speed).abs().max())
        speed = (1.0 - _RELAX) * speed + _RELAX * updated
        velocity = _vector(mesh, speed)
        if change < tolerance:
            break
    return distance, speed, steps


def _initial(
    model: TurbulenceConfig, mesh: IGrid, distance: Tensor
) -> TurbulenceState:
    """Equilibrium start for the selected closure."""
    if isinstance(model, SpalartAllmarasTurbulence):
        return _initial_spalart(mesh, distance)
    return _initial_k_epsilon(mesh, distance)


def _initial_k_epsilon(mesh: IGrid, distance: Tensor) -> TurbulenceState:
    """Equilibrium ``k`` and a log-layer dissipation."""
    nu = CellField.uniform(mesh, _NU, dimViscosity, name=NU)
    k_value = _UTAU**2 / math.sqrt(_CMU)
    k_data = torch.full((mesh.num_cells,), k_value, dtype=mesh.dtype)
    k = _scalar(mesh, k_data, "k", KqRWallFunctionBC())
    epsilon_data = _CMU**0.75 * k_value**1.5 / (_KAPPA * distance)
    epsilon = _scalar(mesh, epsilon_data, "epsilon", EpsilonWallFunctionBC())
    nut = _scalar(
        mesh,
        torch.zeros(mesh.num_cells, dtype=mesh.dtype),
        "nut",
        NutKWallFunctionBC(),
    )
    return TurbulenceState(
        nu,
        {K: k, EPSILON: epsilon},
        wall_distance=distance,
        nut=nut,
    )


def _initial_spalart(mesh: IGrid, distance: Tensor) -> TurbulenceState:
    """Mixing-length ``nuTilda``, zero on the wall.

    ``nut = kappa u_tau min(y, 0.2 delta)`` is the log-layer equilibrium.
    ``fv1`` then removes it inside the viscous sublayer.
    """
    nu = CellField.uniform(mesh, _NU, dimViscosity, name=NU)
    mixing = torch.minimum(distance, distance.new_full((), 0.2 * _HALF))
    zero = DirichletBC(torch.zeros(()))
    nu_tilda = _scalar(mesh, _KAPPA * _UTAU * mixing, "nuTilda", zero)
    nut = _scalar(
        mesh, torch.zeros(mesh.num_cells, dtype=mesh.dtype), "nut", zero
    )
    return TurbulenceState(
        nu, {NU_TILDA: nu_tilda}, wall_distance=distance, nut=nut
    )


def _momentum(mesh: IGrid, viscosity: CellField, speed: Tensor) -> Tensor:
    """``d/dy((nu+nut) du/dy) = -G`` with the eddy viscosity frozen."""
    unknown = correct_boundary(
        CellField(
            mesh, speed.clone(), dimension=dimVelocity, name=FieldName("u")
        ).with_boundary_conditions(_dirichlet_walls())
    )
    matrix = laplacian(viscosity, unknown, _SCHEME)
    matrix = matrix.add_source(-_G * mesh.cell_volumes)
    values, performance = solve(matrix, _scalar_solver(), speed)
    if not performance.converged:
        raise RuntimeError("channel momentum did not converge")
    return values


def _scalar(
    mesh: IGrid,
    data: Tensor,
    name: str,
    wall: BoundaryCondition,
) -> CellField:
    """Scalar field with one wall function and empty end patches."""
    patches: dict[PatchName, BoundaryCondition] = {
        DomainBoundaryPatch.Y_MINUS: wall,
        DomainBoundaryPatch.Y_PLUS: wall,
    }
    for name_patch in _EMPTY:
        patches[name_patch] = EmptyBC()
    dimension = {
        "k": dimTurbulentKineticEnergy,
        "epsilon": dimTurbulentDissipationRate,
        "nut": dimViscosity,
        "nuTilda": dimViscosity,
    }[name]
    field = CellField(
        mesh, data, dimension, name=FieldName(name)
    ).with_boundary_conditions(patches)
    # Coupled epsilon/nut wall conditions are evaluated by the transport model.
    if isinstance(wall, LocalBoundaryCondition):
        return correct_boundary(field)
    return field


def _vector(mesh: IGrid, speed: Tensor) -> CellField:
    """Streamwise velocity with no-slip walls."""
    data = torch.zeros(mesh.num_cells, 3, dtype=mesh.dtype)
    data[:, 0] = speed
    patches: dict[PatchName, BoundaryCondition] = {
        DomainBoundaryPatch.Y_MINUS: NoSlipBC(),
        DomainBoundaryPatch.Y_PLUS: NoSlipBC(),
    }
    for name in _EMPTY:
        patches[name] = EmptyBC()
    return correct_boundary(
        CellField(
            mesh, data, dimension=dimVelocity, name=VELOCITY
        ).with_boundary_conditions(patches)
    )


def _dirichlet_walls() -> dict[PatchName, BoundaryCondition]:
    """No-slip value on the scalar momentum unknown."""
    zero = DirichletBC(torch.zeros(()))
    patches: dict[PatchName, BoundaryCondition] = {
        DomainBoundaryPatch.Y_MINUS: zero,
        DomainBoundaryPatch.Y_PLUS: zero,
    }
    for name in _EMPTY:
        patches[name] = EmptyBC()
    return patches


def _mesh(n_cells: int) -> IGrid:
    """Column from ``y = 0`` to ``y = 2``. Other faces are empty.

    A uniform spacing ``2/n_cells`` puts the first cell centre at
    ``y+ = 1600/n_cells`` for this ``Re_tau``.
    """
    domain = fluxel.BoundingBox((0.0, 0.0, 0.0), (0.1, _HEIGHT, 0.1))
    manager = fluxel.FluxelManager(domain, (1, n_cells, 1), 0)
    built = manager.build_axis_projected_mesh(
        mesh_path=None, target_level=0, refinement_regions=[]
    )
    mesh = AxisProjectedGrid.create(
        built, dtype=torch.float64, device=torch.device("cpu")
    )
    return mesh.with_empty_patches(_EMPTY)


def _schemes() -> FvDiscretization:
    """Steady upwind transport and an orthogonal Laplacian."""
    config = FvSchemesConfig.model_validate(
        {
            "ddtSchemes": {"default": "steadyState"},
            "gradSchemes": {"default": "Gauss linear"},
            "divSchemes": {"default": "Gauss upwind"},
            "laplacianSchemes": {"default": "Gauss linear orthogonal"},
            "interpolationSchemes": {"default": "linear"},
            "snGradSchemes": {"default": "orthogonal"},
        }
    )
    return FvDiscretization(config)


def _solution() -> FvSolutionConfig:
    """Turbulence solvers. Momentum is solved outside this dictionary."""
    entry = {
        "solver": "PBiCGStab",
        "preconditioner": "DILU",
        "tolerance": 1.0e-8,
        "relTol": 0.1,
    }
    return FvSolutionConfig.model_validate(
        {
            "solvers": {"(k|epsilon|tau|nuTilda)": entry},
            "relaxationFactors": {
                "equations": {
                    "k": 0.5,
                    "epsilon": 0.5,
                    "tau": 0.5,
                    "nuTilda": 0.5,
                }
            },
        }
    )


def _scalar_solver() -> KrylovSolverConfig:
    """Symmetric Laplacian solver for the streamwise velocity."""
    return KrylovSolverConfig(
        solver=SolverType.PCG,
        preconditioner=PreconditionerType.DIC,
        tolerance=1e-10,
        relTol=0.0,
        maxIter=2000,
    )


def _spalding(y_plus: Tensor) -> Tensor:
    """Invert Spalding's law, ``y+ = u+ + (1/E)(exp(kappa u+) - series)``."""
    guess = torch.log(torch.clamp(_E_COEFF * y_plus, min=1.0)) / _KAPPA
    u_plus = torch.where(y_plus < 5.0, y_plus, guess)
    for _ in range(12):
        ku = _KAPPA * u_plus
        exponential = torch.exp(torch.clamp(ku, max=50.0))
        series = exponential - 1.0 - ku - 0.5 * ku**2 - ku**3 / 6.0
        residual = u_plus + series / _E_COEFF - y_plus
        slope = _kappa_slope(exponential, ku)
        u_plus = u_plus - residual / slope
    return u_plus


def _kappa_slope(exponential: Tensor, ku: Tensor) -> Tensor:
    """Derivative of Spalding's law with respect to ``u+``."""
    return (
        1.0
        + (_KAPPA * exponential - _KAPPA - _KAPPA * ku - 0.5 * _KAPPA * ku**2)
        / _E_COEFF
    )


def _plot(
    profiles: list[tuple[str, int, Tensor, Tensor, float]],
) -> None:
    """Spalding's law with the wall-function and wall-resolved profiles."""
    y_line = torch.logspace(0.0, math.log10(3.0e3), 200)
    figure, axis = plt.subplots(figsize=(6.2, 5.0))
    axis.plot(
        y_line.numpy(),
        _spalding(y_line).numpy(),
        color="black",
        linewidth=1.5,
        label="Spalding",
    )
    for label, n_cells, y_plus, u_plus, _error in profiles:
        first = 1600.0 / n_cells
        resolved = n_cells != _N
        axis.plot(
            y_plus.numpy(),
            u_plus.numpy(),
            marker="o",
            linestyle="none",
            markersize=2.0 if resolved else 5.0,
            label=f"{label}, y+~{first:.0f}",
        )
    axis.set_xscale("log")
    axis.set_xlabel("y+")
    axis.set_ylabel("u+")
    axis.set_title(f"Channel wall law, Re_tau = {_UTAU * _HALF / _NU:.0f}")
    axis.legend(loc="best")
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
