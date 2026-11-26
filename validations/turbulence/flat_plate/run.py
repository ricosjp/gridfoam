"""Turbulent boundary layer on an immersed flat plate with kOmegaSST.

A zero-pressure-gradient plate starts at the inlet ``x = 0`` in a
uniform stream ``U = 1`` with ``nu = 1e-6``, so ``Re_x`` reaches ``2e6``
at the outlet.  The plate is the floor of the domain (wall functions on
an immersed wall are checked in ``verifications/consistency/wall_offset``);
the top is a slip surface 0.5 above it.  The near-wall cells
are refined so that the first cell centre sits near ``y+ = 60``, inside
the log layer where the wall functions (``nutkWallFunction``,
``omegaWallFunction``, ``kqRWallFunction``) apply.  The inflow carries
5 % turbulence with an eddy-viscosity ratio of 100 so that the layer is
turbulent from near the leading edge; with weaker inflow turbulence
``kOmegaSST`` stays nearly laminar for a while and then turns turbulent,
which the turbulent-plate correlations below do not describe.

The local skin friction ``Cf = tau_w / (rho U^2 / 2)`` comes from the
force integration on strips of the plate's fluid side and is compared
for ``2e5 <= Re_x <= 2e6`` with two correlations for a turbulent plate:

* White (2006), *Viscous Fluid Flow*, 3rd ed., eq. 6-70:
  ``Cf = 0.455 / ln(0.06 Re_x)^2``;
* Schlichting (1979), *Boundary-Layer Theory*, 7th ed., eq. 21.12
  (1/7-power law): ``Cf = 0.0592 Re_x^-0.2``.

Run from the repository root:

    uv run python validations/turbulence/flat_plate/run.py
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor

from gridfoam.core.grid._patch_faces import PatchFaces
from gridfoam.fv.operators.grad import grad
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.enums import DomainBoundaryPatch, GradScheme
from gridfoam.meta.field_names import NU_EFF
from gridfoam.post.forces.integration import integrate_forces
from gridfoam.runner import Runner, RunState

_HERE = Path(__file__).resolve().parent
_PLOT = _HERE / "plots" / "skin_friction.png"
_NU = 1.0e-6
_SPEED = 1.0
_LOWER = (0.0, 0.0, 0.0)
_UPPER = (2.0, 0.5, 0.05)
_ROOT = (40, 10, 1)
_LEVEL = 4
# 5 % intensity and an eddy-viscosity ratio of 100.  With 1 % and 10 the
# model stays nearly laminar (Cf near Blasius) up to Re_x ~ 8e5 and then
# turns turbulent on its own; the correlations assume a turbulent layer
# from the leading edge.
_K_IN = 1.5 * 0.05**2
_OMEGA_IN = _K_IN / (100.0 * _NU)
_STRIPS = np.linspace(0.1, 2.0, 20)
_RANGE = (2.0e5, 2.0e6)
_TOLERANCE = 0.08  # relative, against the mean of the two correlations


def main() -> None:
    """Converge the plate, extract Cf(x) and compare with correlations."""
    state = Runner(_config()).run()
    if not state.converged:
        raise SystemExit("the plate did not reach the residual control")
    reynolds, friction, y_plus = _skin_friction(state)
    white = _white(reynolds)
    power = _schlichting(reynolds)
    reference = 0.5 * (white + power)
    inside = (reynolds >= _RANGE[0]) & (reynolds <= _RANGE[1])
    gap = np.abs(friction - reference) / reference
    for re_x, cf, yp, cw, cs in zip(
        reynolds, friction, y_plus, white, power, strict=True
    ):
        print(
            f"Re_x {re_x:9.3e}  Cf {cf:.5f}  White {cw:.5f}  "
            f"1/7 law {cs:.5f}  first-cell y+ {yp:6.1f}"
        )
    worst = float(gap[inside].max())
    print(f"steps {state.index}; largest gap to the correlations {worst:.1%}")
    _plot(reynolds, friction, inside)
    print(_PLOT)
    if worst > _TOLERANCE:
        raise SystemExit(f"skin friction off by {worst:.1%}")


def _white(reynolds: np.ndarray) -> np.ndarray:
    return 0.455 / np.log(0.06 * reynolds) ** 2


def _schlichting(reynolds: np.ndarray) -> np.ndarray:
    return 0.0592 * reynolds**-0.2


def _config() -> GridfoamConfig:
    """Case dictionary."""
    regions = [
        {"min": [0.0, 0.0, 0.0], "max": [2.0, 0.025, 0.05], "level": _LEVEL},
        {"min": [0.0, 0.0, 0.0], "max": [2.0, 0.06, 0.05], "level": _LEVEL - 1},
        {"min": [0.0, 0.0, 0.0], "max": [2.0, 0.15, 0.05], "level": _LEVEL - 2},
    ]
    wall, inlet, outlet = ["domain:yMinus"], ["domain:xMinus"], ["domain:xPlus"]
    sides = ["domain:yPlus"]
    empty = {"type": "empty", "patches": ["domain:zMinus", "domain:zPlus"]}

    def scalar(value: float, wall_type: str) -> dict:  # type: ignore[type-arg]
        return {
            "inlet": {"type": "fixedValue", "patches": inlet, "value": value},
            "outlet": {"type": "zeroGradient", "patches": outlet},
            "sides": {"type": "zeroGradient", "patches": sides},
            "wall": {"type": wall_type, "patches": wall},
            "frontAndBack": empty,
        }

    solver = {
        "solver": "PBiCGStab",
        "preconditioner": "DILU",
        "tolerance": 1e-8,
        "relTol": 0.1,
    }
    data = {
        "fluxel": {
            "domain": {
                "coordinate_system": "cartesian",
                "lower": list(_LOWER),
                "upper": list(_UPPER),
            },
            "root_resolution": list(_ROOT),
            "target_level": _LEVEL,
            "n_leaf_refinement": 0,
            "refinement_regions": regions,
            "ibm_type": "axis_projected",
            "motion": "static",
        },
        "simulator": {
            "control": {
                "deltaT": 1.0,
                "endTime": 6000,
                "writeInterval": 100000,
                "precision": "float64",
                "output": {
                    "output_dir": str(_HERE / "outputs"),
                    "base_name": "plate",
                    "overwrite_file": True,
                },
            },
            "fvSchemes": {
                "ddtSchemes": {"default": "steadyState"},
                "gradSchemes": {"default": "Gauss linear"},
                "divSchemes": {
                    "default": "none",
                    "div(phi,U)": "Gauss linearUpwind grad(U)",
                    "div(phi,k)": "Gauss upwind",
                    "div(phi,omega)": "Gauss upwind",
                    "div((nuEff*dev2(T(grad(U)))))": "Gauss linear",
                },
                "laplacianSchemes": {"default": "Gauss linear corrected"},
                "interpolationSchemes": {"default": "linear"},
                "snGradSchemes": {"default": "corrected"},
                "wallDist": {"method": "meshWave"},
            },
            "fvSolution": {
                "solvers": {
                    "p": {
                        "solver": "PCG",
                        "preconditioner": "DIC",
                        "tolerance": 1e-8,
                        "relTol": 0.05,
                    },
                    "(U|k|omega)": solver,
                },
                "SIMPLE": {
                    "nNonOrthogonalCorrectors": 0,
                    "consistent": True,
                    "residualControl": {
                        "p": 1e-5,
                        "U": 1e-6,
                        "k": 1e-6,
                        "omega": 1e-6,
                    },
                    "pRefCell": 0,
                    "pRefValue": 0,
                },
                "relaxationFactors": {
                    "fields": {"p": 1.0},
                    "equations": {"U": 0.8, "k": 0.7, "omega": 0.7},
                },
            },
            "conditions": {
                "U": {
                    "dimension": "[0 1 -1 0 0 0 0]",
                    "internal": [_SPEED, 0.0, 0.0],
                    "boundary": {
                        "inlet": {
                            "type": "fixedValue",
                            "patches": inlet,
                            "value": [_SPEED, 0.0, 0.0],
                        },
                        "outlet": {"type": "zeroGradient", "patches": outlet},
                        "sides": {"type": "slip", "patches": sides},
                        "wall": {"type": "noSlip", "patches": wall},
                        "frontAndBack": empty,
                    },
                },
                "p": {
                    "dimension": "[0 2 -2 0 0 0 0]",
                    "internal": 0.0,
                    "boundary": {
                        "inlet": {"type": "zeroGradient", "patches": inlet},
                        "outlet": {
                            "type": "fixedValue",
                            "patches": outlet,
                            "value": 0.0,
                        },
                        "walls": {
                            "type": "zeroGradient",
                            "patches": [*sides, *wall],
                        },
                        "frontAndBack": empty,
                    },
                },
                "k": {
                    "dimension": "[0 2 -2 0 0 0 0]",
                    "internal": _K_IN,
                    "boundary": scalar(_K_IN, "kqRWallFunction"),
                },
                "omega": {
                    "dimension": "[0 0 -1 0 0 0 0]",
                    "internal": _OMEGA_IN,
                    "boundary": scalar(_OMEGA_IN, "omegaWallFunction"),
                },
                "nut": {
                    "dimension": "[0 2 -1 0 0 0 0]",
                    "internal": 0.0,
                    "boundary": {
                        "inlet": {
                            "type": "calculated",
                            "patches": inlet,
                            "value": 0.0,
                        },
                        "outlet": {
                            "type": "calculated",
                            "patches": outlet,
                            "value": 0.0,
                        },
                        "sides": {
                            "type": "calculated",
                            "patches": sides,
                            "value": 0.0,
                        },
                        "wall": {"type": "nutkWallFunction", "patches": wall},
                        "frontAndBack": empty,
                    },
                },
            },
            "properties": {
                "transport": {"type": "Newtonian", "nu": _NU},
                "turbulence": {
                    "simulationType": "RAS",
                    "model": "kOmegaSST",
                    "turbulence": True,
                    "printCoeffs": False,
                },
            },
            "device": "cpu",
        },
    }
    return GridfoamConfig.model_validate(data)


def _skin_friction(
    state: RunState,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strip-averaged ``Cf`` and first-cell ``y+`` on the plate's upper side."""
    velocity = state.velocity
    grid = velocity.grid
    gradient = grad(velocity, GradScheme.GAUSS_LINEAR)
    upper = list(grid.patches[DomainBoundaryPatch.Y_MINUS])
    reynolds, friction, y_plus = [], [], []
    for start, stop in zip(_STRIPS, _STRIPS[1:], strict=False):
        strip = []
        for side in upper:
            x_face = grid.cell_centers[side.adj_cells, 0] + side.d_vec[:, 0]
            keep = (
                (x_face >= start) & (x_face < stop) & (side.Sf[:, 1].abs() > 0)
            )
            if bool(keep.any()):
                strip.append(_subset(side, keep))
        loads = integrate_forces(
            strip,
            state.pressure,
            velocity,
            state.fields[NU_EFF],
            gradient,
            rho=1.0,
            center=torch.zeros(3, dtype=grid.dtype),
            surface_integration=True,
        )
        area = float(sum(side.mag_Sf.sum() for side in strip))
        tau = abs(float(loads.viscous_force[0])) / area
        middle = 0.5 * (start + stop)
        reynolds.append(_SPEED * middle / _NU)
        friction.append(tau / (0.5 * _SPEED**2))
        first = float(torch.cat([side.mag_d for side in strip]).mean())
        y_plus.append(first * (tau**0.5) / _NU)
    return np.array(reynolds), np.array(friction), np.array(y_plus)


def _subset(side: PatchFaces, keep: Tensor) -> PatchFaces:
    """The faces of ``side`` selected by ``keep``."""
    idx = side.idx[keep]
    mask = torch.zeros_like(side.mask)
    mask[idx] = True
    return replace(
        side,
        mask=mask,
        idx=idx,
        adj_cells=side.adj_cells[keep],
        d_vec=side.d_vec[keep],
        mag_d=side.mag_d[keep],
        Sf=side.Sf[keep],
        mag_Sf=side.mag_Sf[keep],
        near_boundary=side.near_boundary[keep],
        anchor_id=side.anchor_id[keep],
        wall_normal=side.wall_normal[keep],
        half_width=side.half_width[keep],
    )


def _plot(
    reynolds: np.ndarray, friction: np.ndarray, inside: np.ndarray
) -> None:
    """Cf against Re_x with both correlations."""
    line = np.geomspace(reynolds.min(), reynolds.max(), 200)
    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    axis.plot(line, _white(line), color="black", label="White (2006)")
    axis.plot(
        line,
        _schlichting(line),
        color="grey",
        linestyle="--",
        label="1/7-power law",
    )
    axis.plot(
        reynolds, friction, marker="o", linestyle="none", label="kOmegaSST"
    )
    axis.axvspan(*_RANGE, color="grey", alpha=0.1)
    axis.set_xscale("log")
    axis.set_xlabel("Re_x")
    axis.set_ylabel("Cf")
    axis.set_title("Turbulent flat plate (judged range shaded)")
    axis.legend()
    axis.grid(True, which="both", alpha=0.3)
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
