"""Channel wall law while the immersed walls slide across the grid.

The axis-projected grid places cell centres wherever the geometry cuts
them, so the first centre can sit anywhere from on the wall to a full
cell away. A wall treatment that reads only the centre distance would
change the flow with that cut. This case drives the channel of
``validations/turbulence/channel`` between two immersed STL walls and
moves both walls through one cell width in ``_OFFSETS`` steps. The first
centre then sweeps ``0 < s/h < 1`` while the grid stays fixed.

For each offset and for ``kEpsilon`` and ``kOmegaSST`` the fluid cells
are compared with Spalding's law, and the centreline ``u+`` is tracked.
On the converged flow a uniform heat source ``S`` is then conducted to
walls held at ``T = 0`` through ``nu/Pr + alphat`` with
``alphatWallFunction``. The wall heat flux ``q_w = S delta`` falls
linearly across the channel like the shear stress, so
``T+ = T u_tau / q_w`` is compared with Jayatilleke's thermal law of the
wall. A wall treatment that is independent of the cut keeps the
log-layer gaps and the centreline ``u+`` and ``T+`` flat across the
sweep.

Run from the repository root:

    uv run python verifications/consistency/wall_offset/run.py
"""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import fluxel
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from torch import Tensor

from gridfoam.algorithm.support.wall_distance import wall_distance
from gridfoam.boundary.conditions.basic import DirichletBC, EmptyBC, NoSlipBC
from gridfoam.boundary.conditions.interfaces import (
    BoundaryCondition,
    LocalBoundaryCondition,
)
from gridfoam.boundary.conditions.wall import (
    AlphatWallFunctionBC,
    EpsilonWallFunctionBC,
    KqRWallFunctionBC,
    NutKWallFunctionBC,
    OmegaWallFunctionBC,
)
from gridfoam.boundary.conditions.wall_law import (
    jayatilleke_p,
    y_plus_thermal,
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
    BoussinesqConfig,
    FvSchemesConfig,
    FvSolutionConfig,
    KEpsilonTurbulence,
    KOmegaSSTTurbulence,
    KrylovSolverConfig,
    PatchName,
    TurbulenceConfig,
)
from gridfoam.meta.enums import (
    DomainBoundaryPatch,
    LaplacianScheme,
    PreconditionerType,
    SolverType,
)
from gridfoam.meta.field_names import (
    ALPHA_T,
    EPSILON,
    NU,
    OMEGA,
    PHI,
    TEMPERATURE,
    VELOCITY,
    FieldName,
    K,
)
from gridfoam.physics.heat.temperature import refresh_alphat
from gridfoam.physics.turbulence.factory import make_turbulence
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.utils.dimensions import (
    dimSpecificDissipationRate,
    dimTemperature,
    dimTurbulentDissipationRate,
    dimTurbulentKineticEnergy,
    dimVelocity,
    dimViscosity,
    dimVolumetricFlux,
)

_SPACING = 0.05
_BELOW = 2
_CELLS = 44  # 40 across the channel and 2 solid cells per side
_NU = 1.0e-4
_UTAU = 0.16
_KAPPA = 0.41
_E_COEFF = 9.8
_CMU = 0.09
_OFFSETS = 6
_ITERS = 300
_TOLERANCE = 1.0e-5
_RELAX = 0.4
_LOG_GAP = 1.25
# The linear flux between the first two centres still leaves ~0.9 u+.
_CENTRE_SPREAD = 2.0
_PR = 0.7
_PRT = 0.85
_SOURCE = 1.0
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "offset.png"
_SCHEME = LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL
_EMPTY = (
    DomainBoundaryPatch.X_MINUS,
    DomainBoundaryPatch.X_PLUS,
    DomainBoundaryPatch.Z_MINUS,
    DomainBoundaryPatch.Z_PLUS,
)
_IMMERSED: tuple[PatchName, ...] = ("lower", "upper")
_WALLS = (
    DomainBoundaryPatch.Y_MINUS,
    DomainBoundaryPatch.Y_PLUS,
    *_IMMERSED,
)


@dataclass(frozen=True)
class OffsetResult:
    """Fluid profile and its scores at one wall offset.

    Attributes
    ----------
    first : float
        First fluid centre distance over the cell width, ``s/h``.
    y_plus : Tensor
        Wall distance of each fluid cell in wall units.
    u_plus : Tensor
        Streamwise speed of each fluid cell in wall units.
    log_gap : float
        Mean ``|u+|`` gap to Spalding on ``30 < y+ < 300``.
    centre : float
        Largest ``u+`` of the channel.
    t_plus : Tensor
        Temperature of each fluid cell in wall units.
    thermal_gap : float
        Mean ``|T+|`` gap to Jayatilleke on ``30 < y+ < 300``.
    thermal_centre : float
        Largest ``T+`` of the channel.
    steps : int
        Iterations to the steady profile.
    """

    first: float
    y_plus: Tensor
    u_plus: Tensor
    log_gap: float
    centre: float
    t_plus: Tensor
    thermal_gap: float
    thermal_centre: float
    steps: int


def main() -> None:
    """Sweep the wall offset for each closure, plot and check flatness."""
    closures: tuple[tuple[str, TurbulenceConfig], ...] = (
        ("k-epsilon", KEpsilonTurbulence()),
        ("k-omega SST", KOmegaSSTTurbulence()),
    )
    series = []
    failed = False
    for label, model in closures:
        results = [
            _run(model, (index + 0.5) / _OFFSETS) for index in range(_OFFSETS)
        ]
        for result in results:
            print(
                f"{label}: s/h {result.first:.3f}, "
                f"first y+ {float(result.y_plus.min()):6.2f}, "
                f"log-layer |u+| {result.log_gap:.3f}, "
                f"centre u+ {result.centre:.3f}, "
                f"log-layer |T+| {result.thermal_gap:.3f}, "
                f"centre T+ {result.thermal_centre:.3f}, "
                f"steps {result.steps}"
            )
        for name, gaps, centres in (
            (
                "u+",
                [result.log_gap for result in results],
                [result.centre for result in results],
            ),
            (
                "T+",
                [result.thermal_gap for result in results],
                [result.thermal_centre for result in results],
            ),
        ):
            spread = max(centres) - min(centres)
            print(
                f"{label}: worst log-layer |{name}| {max(gaps):.3f}, "
                f"centre {name} spread {spread:.3f}"
            )
            failed = failed or max(gaps) > _LOG_GAP
            failed = failed or spread > _CENTRE_SPREAD
        series.append((label, results))
    _plot(series)
    print(_PLOT)
    if failed:
        raise SystemExit("the wall law depends on where the wall cuts the grid")


def _run(model: TurbulenceConfig, fraction: float) -> OffsetResult:
    """March the channel whose walls sit ``fraction`` into a cell.

    Both walls are cut alike, so the half-height is
    ``1 - fraction * h``. The drive keeps ``u_tau`` fixed.
    """
    lower = (_BELOW + fraction) * _SPACING
    upper = _CELLS * _SPACING - lower
    drive = _UTAU**2 / (0.5 * (upper - lower))
    mesh = _mesh(lower, upper)
    centres = mesh.cell_centers[:, 1]
    fluid = (centres > lower) & (centres < upper)
    distance = wall_distance(mesh, _WALLS)
    speed = _spalding(distance * _UTAU / _NU) * _UTAU
    state = _initial(model, mesh, distance)
    phi = FaceField.zeros(mesh, dimVolumetricFlux, name=PHI)
    context = SolverContext(_schemes(), SolverProvider(_solution()))
    transport = make_turbulence(model, context)
    velocity = _vector(mesh, speed)
    steps = 0
    while steps < _ITERS:
        steps += 1
        state = transport.correct(velocity, phi, state)
        if state.nu_eff is None:
            raise RuntimeError("turbulence did not build nuEff")
        updated = _momentum(mesh, state.nu_eff, speed, drive)
        change = float((updated - speed).abs().max())
        speed = (1.0 - _RELAX) * speed + _RELAX * updated
        velocity = _vector(mesh, speed)
        if change < _TOLERANCE:
            break
    half = 0.5 * (upper - lower)
    temperature = _temperature(mesh, state, phi)
    wall_gap = torch.minimum(centres - lower, upper - centres)[fluid]
    y_plus = wall_gap * _UTAU / _NU
    u_plus = speed[fluid] / _UTAU
    # q_w = S delta: all heat of a half channel leaves through its wall.
    t_plus = temperature[fluid] * _UTAU / (_SOURCE * half)
    first = float(wall_gap.min()) / _SPACING
    return OffsetResult(
        first=first,
        y_plus=y_plus,
        u_plus=u_plus,
        log_gap=_log_gap(y_plus, u_plus),
        centre=float(u_plus.max()),
        t_plus=t_plus,
        thermal_gap=_thermal_gap(y_plus, t_plus),
        thermal_centre=float(t_plus.max()),
        steps=steps,
    )


def _temperature(mesh: IGrid, state: TurbulenceState, phi: FaceField) -> Tensor:
    """``d/dy((nu/Pr + alphat) dT/dy) = -S`` with ``T = 0`` on the walls."""
    heat = BoussinesqConfig.model_validate(
        {"beta": 0.0, "TRef": 0.0, "Pr": _PR, "Prt": _PRT}
    )
    template = CellField.zeros(mesh, dimViscosity, name=ALPHA_T)
    alphat = refresh_alphat(
        template.with_boundary_conditions(
            _walls(AlphatWallFunctionBC(Pr=_PR, Prt=_PRT))
        ),
        phi,
        state.nu,
        state.nut,
        state.get(K),
        heat,
    )
    diffusivity = alphat + _NU / _PR
    unknown = correct_boundary(
        CellField.zeros(
            mesh, dimTemperature, name=TEMPERATURE
        ).with_boundary_conditions(_walls(DirichletBC(torch.zeros(()))))
    )
    matrix = laplacian(diffusivity, unknown, _SCHEME)
    matrix = matrix.add_source(-_SOURCE * mesh.cell_volumes)
    values, performance = solve(matrix, _scalar_solver(), unknown.data)
    if not performance.converged:
        raise RuntimeError("channel temperature did not converge")
    return values


def _thermal_law(y_plus: Tensor) -> Tensor:
    """Jayatilleke: ``Pr y+`` below the thermal sublayer, log law above."""
    prat = torch.tensor(_PR / _PRT, dtype=y_plus.dtype)
    jay = jayatilleke_p(prat)
    edge = y_plus_thermal(_KAPPA, _E_COEFF, jay, prat, y_plus)
    logged = torch.log(torch.clamp(_E_COEFF * y_plus, min=1.0)) / _KAPPA
    return torch.where(y_plus > edge, _PRT * (logged + jay), _PR * y_plus)


def _thermal_gap(y_plus: Tensor, t_plus: Tensor) -> float:
    """Mean gap to the thermal law on ``30 < y+ < 300``."""
    band = (y_plus > 30.0) & (y_plus < 300.0)
    if int(band.sum()) == 0:
        raise RuntimeError("no cell lies in the log layer")
    return float((t_plus[band] - _thermal_law(y_plus[band])).abs().mean())


def _log_gap(y_plus: Tensor, u_plus: Tensor) -> float:
    """Mean gap to Spalding on ``30 < y+ < 300``."""
    band = (y_plus > 30.0) & (y_plus < 300.0)
    if int(band.sum()) == 0:
        raise RuntimeError("no cell lies in the log layer")
    return float((u_plus[band] - _spalding(y_plus[band])).abs().mean())


def _initial(
    model: TurbulenceConfig, mesh: IGrid, distance: Tensor
) -> TurbulenceState:
    """Equilibrium ``k`` and a log-layer ``epsilon`` or ``omega``."""
    nu = CellField.uniform(mesh, _NU, dimViscosity, name=NU)
    k_value = _UTAU**2 / math.sqrt(_CMU)
    k_data = torch.full((mesh.num_cells,), k_value, dtype=mesh.dtype)
    k = _scalar(mesh, k_data, "k", KqRWallFunctionBC())
    floor = distance.new_full((), 0.1 * _SPACING)
    epsilon_data = (
        _CMU**0.75 * k_value**1.5 / (_KAPPA * torch.maximum(distance, floor))
    )
    if isinstance(model, KOmegaSSTTurbulence):
        omega_data = epsilon_data / (_CMU * k_value)
        omega = _scalar(mesh, omega_data, "omega", OmegaWallFunctionBC())
        transported = {K: k, OMEGA: omega}
    else:
        wall = EpsilonWallFunctionBC()
        epsilon = _scalar(mesh, epsilon_data, "epsilon", wall)
        transported = {K: k, EPSILON: epsilon}
    nut = _scalar(
        mesh,
        torch.zeros(mesh.num_cells, dtype=mesh.dtype),
        "nut",
        NutKWallFunctionBC(),
    )
    return TurbulenceState(nu, transported, wall_distance=distance, nut=nut)


def _momentum(
    mesh: IGrid, viscosity: CellField, speed: Tensor, drive: float
) -> Tensor:
    """``d/dy((nu+nut) du/dy) = -G`` with the eddy viscosity frozen."""
    unknown = correct_boundary(
        CellField(
            mesh, speed.clone(), dimension=dimVelocity, name=FieldName("u")
        ).with_boundary_conditions(_walls(DirichletBC(torch.zeros(()))))
    )
    matrix = laplacian(viscosity, unknown, _SCHEME)
    matrix = matrix.add_source(-drive * mesh.cell_volumes)
    values, performance = solve(matrix, _scalar_solver(), speed)
    if not performance.converged:
        raise RuntimeError("channel momentum did not converge")
    return values


def _walls(wall: BoundaryCondition) -> dict[PatchName, BoundaryCondition]:
    """``wall`` on every wall patch and ``empty`` on the column sides."""
    patches: dict[PatchName, BoundaryCondition] = dict.fromkeys(_WALLS, wall)
    for name in _EMPTY:
        patches[name] = EmptyBC()
    return patches


def _scalar(
    mesh: IGrid, data: Tensor, name: str, wall: BoundaryCondition
) -> CellField:
    """Scalar field with one wall condition on every wall."""
    dimension = {
        "k": dimTurbulentKineticEnergy,
        "epsilon": dimTurbulentDissipationRate,
        "omega": dimSpecificDissipationRate,
        "nut": dimViscosity,
    }[name]
    field = CellField(mesh, data, dimension, name=FieldName(name))
    field = field.with_boundary_conditions(_walls(wall))
    # Coupled wall functions are evaluated by the transport model.
    if isinstance(wall, LocalBoundaryCondition):
        return correct_boundary(field)
    return field


def _vector(mesh: IGrid, speed: Tensor) -> CellField:
    """Streamwise velocity with no-slip walls."""
    data = torch.zeros(mesh.num_cells, 3, dtype=mesh.dtype)
    data[:, 0] = speed
    return correct_boundary(
        CellField(
            mesh, data, dimension=dimVelocity, name=VELOCITY
        ).with_boundary_conditions(_walls(NoSlipBC()))
    )


def _mesh(lower: float, upper: float) -> IGrid:
    """Fixed column with immersed walls at ``lower`` and ``upper``.

    Cells beyond the walls stay in the grid as disconnected solid
    regions; only cells between the walls are scored.
    """
    height = _CELLS * _SPACING
    domain = fluxel.BoundingBox((0.0, 0.0, 0.0), (0.1, height, 0.1))
    manager = fluxel.FluxelManager(domain, (1, _CELLS, 1), 0)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "walls.stl"
        path.write_text(
            _box("lower", -0.5, lower) + _box("upper", upper, height + 0.5)
        )
        built = manager.build_axis_projected_mesh(
            mesh_path=str(path), target_level=0, refinement_regions=[]
        )
    mesh = AxisProjectedGrid.create(
        built, dtype=torch.float64, device=torch.device("cpu")
    )
    return mesh.with_empty_patches(_EMPTY)


def _box(name: str, bottom: float, top: float) -> str:
    """ASCII STL of a slab spanning the column in ``x`` and ``z``."""
    low, high = -0.1, 0.2
    corners = [
        (x, y, z)
        for z in (low, high)
        for y in (bottom, top)
        for x in (low, high)
    ]
    # Corner index = x + 2 y + 4 z over the low/high choices.
    triangles = (
        (0, 3, 1), (0, 2, 3), (4, 5, 7), (4, 7, 6),
        (0, 1, 5), (0, 5, 4), (2, 6, 7), (2, 7, 3),
        (1, 3, 7), (1, 7, 5), (0, 4, 6), (0, 6, 2),
    )  # fmt: skip
    lines = [f"solid {name}"]
    for triangle in triangles:
        lines += ["  facet normal 0 0 0", "    outer loop"]
        lines += [
            "      vertex {} {} {}".format(*corners[index])
            for index in triangle
        ]
        lines += ["    endloop", "  endfacet"]
    lines.append(f"endsolid {name}")
    return "\n".join(lines) + "\n"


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
            "solvers": {"(k|epsilon|omega)": entry},
            "relaxationFactors": {
                "equations": {"k": 0.5, "epsilon": 0.5, "omega": 0.5}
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
        slope = (
            1.0
            + (
                _KAPPA * exponential
                - _KAPPA
                - _KAPPA * ku
                - 0.5 * _KAPPA * ku**2
            )
            / _E_COEFF
        )
        u_plus = u_plus - residual / slope
    return u_plus


def _plot(series: list[tuple[str, list[OffsetResult]]]) -> None:
    """Velocity and temperature profiles, and their scores against ``s/h``."""
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(12.0, 10.0),
        gridspec_kw={"width_ratios": [1.2, 1.0]},
        layout="constrained",
    )
    y_line = torch.logspace(0.0, math.log10(3.0e3), 200)
    panels = (
        (axes[0][0], axes[0][1], "u+", _spalding, "Spalding"),
        (axes[1][0], axes[1][1], "T+", _thermal_law, "Jayatilleke"),
    )
    for profile, score, name, law, law_label in panels:
        profile.plot(
            y_line.numpy(),
            law(y_line).numpy(),
            color="black",
            linewidth=1.5,
            label=law_label,
        )
        _plot_series(profile, score, series, name)
        profile.set_xscale("log")
        profile.set_xlabel("y+")
        profile.set_ylabel(name)
        profile.set_title(f"{name} profiles at every wall offset")
        profile.legend(loc="upper left", title="marker = closure")
        score.axhline(_LOG_GAP, color="grey", linestyle=":", linewidth=1.0)
        for bound in (-_CENTRE_SPREAD / 2.0, _CENTRE_SPREAD / 2.0):
            score.axhline(bound, color="grey", linestyle="--", linewidth=1.0)
        score.axhline(0.0, color="grey", linewidth=0.6)
        score.set_xlim(0.0, 1.0)
        score.set_xlabel("first centre distance from the wall s/h")
        score.set_ylabel(name)
        score.set_title(
            f"{name}: centreline change (solid), log-layer gap (dashed)"
        )
        score.legend(loc="lower left", fontsize="small")
    colourbar = figure.colorbar(
        ScalarMappable(norm=Normalize(0.0, 1.0), cmap="viridis"),
        ax=[axes[0][0], axes[1][0]],
        location="bottom",
        shrink=0.8,
    )
    colourbar.set_label("first centre distance s/h")
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120, bbox_inches="tight")
    plt.close(figure)


def _plot_series(
    profile: plt.Axes,
    score: plt.Axes,
    series: list[tuple[str, list[OffsetResult]]],
    name: str,
) -> None:
    """One quantity, ``u+`` or ``T+``, of every closure and offset.

    The score panel shows each centreline value minus its mean over the
    sweep, which must stay inside the dashed band, and the mean log-layer
    gap to the wall law, which must stay below the dotted line.
    """
    colours = plt.get_cmap("viridis")
    thermal = name == "T+"
    for (label, results), shape in zip(series, ("o", "^"), strict=False):
        for result in results:
            values = result.t_plus if thermal else result.u_plus
            profile.plot(
                result.y_plus.numpy(),
                values.numpy(),
                marker=shape,
                linestyle="none",
                markersize=3.0,
                color=colours(result.first),
            )
        profile.plot(
            [], [], marker=shape, linestyle="none", color="grey", label=label
        )
        ordered = sorted(results, key=lambda result: result.first)
        first = [result.first for result in ordered]
        centres = np.array(
            [
                result.thermal_centre if thermal else result.centre
                for result in ordered
            ]
        )
        (line,) = score.plot(
            first, centres - centres.mean(), marker=shape, label=label
        )
        score.plot(
            first,
            [
                result.thermal_gap if thermal else result.log_gap
                for result in ordered
            ],
            marker=shape,
            linestyle="--",
            color=line.get_color(),
        )


if __name__ == "__main__":
    main()
