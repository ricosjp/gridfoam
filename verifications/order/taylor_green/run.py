"""Decaying Taylor-Green vortices with PISO and PIMPLE.

On the periodic square ``[0, 2 pi]^2`` (one cell thick, ``empty`` front
and back) the Navier-Stokes equations have the exact solution

    u =  sin x cos y F(t),   v = -cos x sin y F(t),
    p = -(cos 2x + cos 2y) F(t)^2 / 4,         F(t) = exp(-2 nu t),

for a viscosity ``nu``.  The convective and pressure terms balance exactly,
so the velocity decays only through viscosity, and every face of the
mesh, including the periodic seams, carries flux.

* **Space**: ``nu = 0.1``, ``backward`` time stepping with
  ``dt = 0.1 h`` on 16, 32 and 64 cells, small enough that the time error
  is negligible; the velocity error at ``t = 1`` must fall at second
  order.
* **Time**: ``nu = 0.5`` on 64 cells, PISO and PIMPLE with ``Euler`` and
  ``backward``
  are run with ``dt = 0.1, 0.05, 0.025, 0.0125``.  The spatial error is the
  same in every run, so the differences between successive step sizes
  give the temporal order, which must be 1 for Euler and 2 for backward.
  The larger viscosity makes the time error dominate the small
  step-size dependence of the Rhie-Chow face flux, whose ``rAU`` contains
  ``V/dt``.
* The kinetic energy must follow ``exp(-4 nu t)``.

Run from the repository root:

    uv run python verifications/order/taylor_green/run.py
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor

from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import PHI, VELOCITY
from gridfoam.runner import Runner, RunState, Simulation
from gridfoam.runner.fields import initialise_flow

_SPACE_NU = 0.1
_TIME_NU = 0.5
_END = 1.0
_DEPTH = 0.1
_SPACE_MESHES = (16, 32, 64)
_SPACE_COURANT_DT = 0.1  # dt = this * h
_TIME_CELLS = 64
_TIME_STEPS = (0.1, 0.05, 0.025, 0.0125)
_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "convergence.png"
# Algorithm, ddt scheme, formal order.
_TIME_SERIES = (
    ("PISO", "Euler", 1),
    ("PISO", "backward", 2),
    ("PIMPLE", "Euler", 1),
    ("PIMPLE", "backward", 2),
)


def main() -> None:
    """Run the space and time studies and check their orders."""
    failed: list[str] = []
    space = []
    for cells in _SPACE_MESHES:
        spacing = 2.0 * math.pi / cells
        state, energy = _run(
            cells, "PISO", "backward", _SPACE_COURANT_DT * spacing, _SPACE_NU
        )
        error = _error(state, _SPACE_NU)
        space.append((spacing, error))
        print(
            f"space: {cells} cells  L2 {error:.3e}  energy ratio {energy:.6f}"
        )
        if abs(energy - 1.0) > 0.05:
            failed.append(
                f"kinetic energy off by {energy - 1.0:+.3f} on {cells}"
            )
    space_order = math.log2(space[-2][1] / space[-1][1])
    print(f"space order {space_order:.2f}")
    if space_order < 1.8:
        failed.append(f"space order {space_order:.2f}")

    time: dict[tuple[str, str], list[Tensor]] = {}
    orders: dict[tuple[str, str], float] = {}
    for algorithm, scheme, formal in _TIME_SERIES:
        fields = [
            _run(_TIME_CELLS, algorithm, scheme, dt, _TIME_NU)[
                0
            ].velocity.data.clone()
            for dt in _TIME_STEPS
        ]
        time[algorithm, scheme] = fields
        jumps = [_rms(a - b) for a, b in zip(fields, fields[1:], strict=False)]
        order = math.log2(jumps[-2] / jumps[-1])
        orders[algorithm, scheme] = order
        print(
            f"time: {algorithm} {scheme}: successive differences "
            + " ".join(f"{jump:.2e}" for jump in jumps)
            + f"  order {order:.2f} (formal {formal})"
        )
        if order < formal - 0.2:
            failed.append(f"{algorithm} {scheme} temporal order {order:.2f}")
    _plot(space, time)
    print(_PLOT)
    if failed:
        raise SystemExit("Taylor-Green check failed: " + "; ".join(failed))


def _config(
    cells: int, algorithm: str, scheme: str, dt: float, nu: float
) -> GridfoamConfig:
    """Periodic Taylor-Green case for one algorithm and step size."""
    control = {"nNonOrthogonalCorrectors": 0, "pRefCell": 0, "pRefValue": 0.0}
    if algorithm == "PISO":
        block = {"PISO": {**control, "nCorrectors": 3}}
    else:
        block = {
            "PIMPLE": {
                **control,
                "nOuterCorrectors": 3,
                "nCorrectors": 2,
                "consistent": False,
            }
        }
    solver = {"tolerance": 1e-12, "relTol": 0.0, "maxIter": 2000}
    tag = f"{algorithm}_{scheme}_{cells}_{dt:g}_nu{nu:g}"
    data = {
        "fluxel": {
            "domain": {
                "coordinate_system": "cartesian",
                "lower": [0.0, 0.0, 0.0],
                "upper": [2.0 * math.pi, 2.0 * math.pi, _DEPTH],
            },
            "root_resolution": [cells, cells, 1],
            "target_level": 0,
            "n_leaf_refinement": 0,
            "periodic": [True, True, False],
            "ibm_type": "axis_projected",
            "motion": "static",
        },
        "simulator": {
            "control": {
                "deltaT": dt,
                "endTime": _END,
                "writeInterval": 1000000,
                "precision": "float64",
                "output": {
                    "output_dir": str(_HERE / "outputs" / tag),
                    "base_name": "tg",
                    "overwrite_file": True,
                },
            },
            "fvSchemes": {
                "ddtSchemes": {"default": scheme},
                "gradSchemes": {"default": "Gauss linear"},
                "divSchemes": {
                    "default": "none",
                    "div(phi,U)": "Gauss linear",
                    "div((nuEff*dev2(T(grad(U)))))": "Gauss linear",
                },
                "laplacianSchemes": {"default": "Gauss linear orthogonal"},
                "interpolationSchemes": {"default": "linear"},
                "snGradSchemes": {"default": "orthogonal"},
            },
            "fvSolution": {
                "solvers": {
                    "p": {"solver": "PCG", "preconditioner": "DIC", **solver},
                    "pFinal": {
                        "solver": "PCG",
                        "preconditioner": "DIC",
                        **solver,
                    },
                    "U": {
                        "solver": "PBiCGStab",
                        "preconditioner": "DILU",
                        **solver,
                    },
                    "UFinal": {
                        "solver": "PBiCGStab",
                        "preconditioner": "DILU",
                        **solver,
                    },
                },
                **block,
                "relaxationFactors": {
                    "fields": {"p": 1.0},
                    "equations": {"U": 1.0},
                },
            },
            "conditions": {
                "U": {
                    "dimension": "[0 1 -1 0 0 0 0]",
                    "internal": [0.0, 0.0, 0.0],
                    "boundary": {
                        "frontAndBack": {
                            "type": "empty",
                            "patches": ["domain:zMinus", "domain:zPlus"],
                        }
                    },
                },
                "p": {
                    "dimension": "[0 2 -2 0 0 0 0]",
                    "internal": 0.0,
                    "boundary": {
                        "frontAndBack": {
                            "type": "empty",
                            "patches": ["domain:zMinus", "domain:zPlus"],
                        }
                    },
                },
            },
            "properties": {
                "transport": {"type": "Newtonian", "nu": nu},
                "turbulence": {"simulationType": "laminar", "model": "Stokes"},
            },
            "device": "cpu",
        },
    }
    return GridfoamConfig.model_validate(data)


def _run(
    cells: int, algorithm: str, scheme: str, dt: float, nu: float
) -> tuple[RunState, float]:
    """March to ``_END``; also return the kinetic energy over the exact one."""

    def start(case: Simulation, index: int, time: float) -> None:
        _start(case, index, nu)

    state = Runner(_config(cells, algorithm, scheme, dt, nu)).run(
        before_step=start
    )
    grid = state.velocity.grid
    energy = float((state.velocity.data**2).sum(dim=1) @ grid.cell_volumes)
    exact_velocity = _velocity(grid.cell_centers, _END, nu)
    exact = float((exact_velocity**2).sum(dim=1) @ grid.cell_volumes)
    return state, energy / exact


def _start(case: Simulation, index: int, nu: float) -> None:
    """Install the exact velocity and pressure before the first step."""
    if index != 1:
        return
    grid = case.mesh.grid
    velocity = case.fields[VELOCITY]
    case.fields[VELOCITY] = velocity.with_data(
        _velocity(grid.cell_centers, 0.0, nu)
    )
    pressure = case.fields[case.pressure_name]
    case.fields[case.pressure_name] = pressure.with_data(
        _pressure(grid.cell_centers, 0.0, nu)
    )
    case.fluxes[PHI] = initialise_flow(case.fields, case.pressure_name)


def _velocity(points: Tensor, time: float, nu: float) -> Tensor:
    decay = math.exp(-2.0 * nu * time)
    x_coord, y_coord = points[:, 0], points[:, 1]
    value = torch.zeros(points.shape[0], 3, dtype=points.dtype)
    value[:, 0] = torch.sin(x_coord) * torch.cos(y_coord) * decay
    value[:, 1] = -torch.cos(x_coord) * torch.sin(y_coord) * decay
    return value


def _pressure(points: Tensor, time: float, nu: float) -> Tensor:
    decay = math.exp(-4.0 * nu * time)
    x_coord, y_coord = points[:, 0], points[:, 1]
    return -0.25 * (torch.cos(2.0 * x_coord) + torch.cos(2.0 * y_coord)) * decay


def _rms(difference: Tensor) -> float:
    return float(torch.sqrt((difference**2).sum(dim=1).mean()))


def _error(state: RunState, nu: float) -> float:
    grid = state.velocity.grid
    return _rms(state.velocity.data - _velocity(grid.cell_centers, _END, nu))


def _plot(
    space: list[tuple[float, float]], time: dict[tuple[str, str], list[Tensor]]
) -> None:
    """Spatial error against h, and successive temporal differences."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    sizes = np.array([row[0] for row in space])
    left.loglog(
        sizes, [row[1] for row in space], marker="o", label="velocity RMS error"
    )
    left.loglog(
        sizes,
        space[0][1] * 1.3 * (sizes / sizes[0]) ** 2,
        color="grey",
        linestyle=":",
        label="slope 2",
    )
    left.set_xlabel("cell size h")
    left.set_title("Space, backward, dt ~ h")
    left.legend(fontsize="small")
    left.grid(True, which="both", alpha=0.3)
    steps = np.array(_TIME_STEPS[1:])
    for (algorithm, scheme), fields in time.items():
        jumps = [_rms(a - b) for a, b in zip(fields, fields[1:], strict=False)]
        right.loglog(steps, jumps, marker="o", label=f"{algorithm} {scheme}")
    for order, style in ((1, "--"), (2, ":")):
        right.loglog(
            steps,
            2e-3 * (steps / steps[0]) ** order,
            color="grey",
            linestyle=style,
            label=f"slope {order}",
        )
    right.set_xlabel("time step dt")
    right.set_ylabel("|U(dt) - U(2 dt)|")
    right.set_title(f"Time, {_TIME_CELLS} cells")
    right.legend(fontsize="x-small")
    right.grid(True, which="both", alpha=0.3)
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
