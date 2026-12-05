"""Differentially heated square cavity at Ra = 1e3.

de Vahl Davis, Int. J. Numer. Methods Fluids 3, 249-264 (1983), Table 1
(https://doi.org/10.1002/fld.1650030305).  The companion comparison
exercise is de Vahl Davis & Jones,
https://doi.org/10.1002/fld.1650030304.  The same case is the
natural-convection benchmark in ANSYS Fluent heat-transfer validation
and in OpenFOAM ``buoyantBoussinesq`` studies.
Hot wall at ``x = 0``, cold wall at ``x = 1``, gravity downward.
``alpha = nu/Pr = 1``, so velocity is already scaled by ``alpha/L``.
The mesh is 32x32; the benchmark values are extrapolated from meshes up
to 81x81.

Reference on the centre lines, Pr = 0.71:

* mean Nusselt number 1.118
* maximum horizontal velocity 3.649 at y = 0.813
* maximum vertical velocity 3.697 at x = 0.178

The peak positions are checked as well as the values: reversing gravity
mirrors the circulation and leaves Nu and both peak values unchanged,
but moves the peaks to y = 0.187 and x = 0.822.

Run from the repository root:

    uv run python validations/heat/heated_cavity/run.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.fv.operators.sn_grad import sn_grad
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.meta.field_names import TEMPERATURE
from gridfoam.runner import Runner, RunState

_N = 32
_NU_REF = 1.118
_U_REF = 3.649
_V_REF = 3.697
_U_AT = 0.813
_V_AT = 0.178
_PLACE = 0.05
_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "centrelines.png"


def main() -> None:
    """Run SIMPLE and compare Nusselt number and centreline peaks."""
    state = _run()
    nusselt = _hot_nusselt(state.fields[TEMPERATURE])
    y_coord, u_vel = _band(state.velocity, along=1, component=0)
    x_coord, v_vel = _band(state.velocity, along=0, component=1)
    u_max = float(u_vel.max())
    v_max = float(v_vel.max())
    u_at = float(y_coord[torch.argmax(u_vel)])
    v_at = float(x_coord[torch.argmax(v_vel)])
    nu_gap = abs(nusselt - _NU_REF) / _NU_REF
    u_gap = abs(u_max - _U_REF) / _U_REF
    v_gap = abs(v_max - _V_REF) / _V_REF
    print(
        f"steps {state.index}, converged {state.converged}, "
        f"Nu {nusselt:.3f} ({nu_gap:.1%}), "
        f"u_max {u_max:.3f} ({u_gap:.1%}) at y = {u_at:.3f}, "
        f"v_max {v_max:.3f} ({v_gap:.1%}) at x = {v_at:.3f}"
    )
    _plot(y_coord, u_vel, x_coord, v_vel, nusselt)
    print(_PLOT)
    if not state.converged:
        raise SystemExit("heated cavity did not reach the residual control")
    misplaced = abs(u_at - _U_AT) > _PLACE or abs(v_at - _V_AT) > _PLACE
    if nu_gap > 0.05 or u_gap > 0.10 or v_gap > 0.10 or misplaced:
        raise SystemExit("heated cavity left the de Vahl Davis values")


def _run() -> RunState:
    """Steady cavity. Stop when the residual control is met."""
    last: RunState | None = None
    for state in Runner.from_config(_CASE).iterate():
        last = state
    if last is None:
        raise RuntimeError("heated cavity took no step")
    return last


def _hot_nusselt(temperature: CellField) -> float:
    """Area-averaged ``-dT/dx`` on the hot wall.

    The patch normal points out of the fluid, so ``snGrad`` on
    ``domain:xMinus`` is already ``-dT/dx``.
    """
    mesh = temperature.grid
    patch = mesh.patches[DomainBoundaryPatch.X_MINUS][0]
    gradient = sn_grad(temperature).boundary_side(patch.kind, patch.side)[
        patch.idx
    ]
    weight = patch.mag_Sf
    return float((gradient * weight).sum() / weight.sum())


def _band(
    velocity: CellField, *, along: int, component: int
) -> tuple[Tensor, Tensor]:
    """Centre-band velocity, averaged across the two cells nearest 0.5."""
    centers = velocity.grid.cell_centers
    across = 1 - along
    half = 0.5 / _N
    band = (centers[:, across] - 0.5).abs() <= half + 1.0e-8
    place = centers[band, along]
    values = velocity.data[band, component]
    bins = torch.round(place * _N - 0.5).to(torch.long)
    unique = torch.unique(bins)
    position = torch.empty(unique.shape[0], dtype=place.dtype)
    sample = torch.empty(unique.shape[0], dtype=values.dtype)
    for index, bin_id in enumerate(unique.tolist()):
        chosen = bins == bin_id
        position[index] = place[chosen].mean()
        sample[index] = values[chosen].mean()
    order = torch.argsort(position)
    return position[order], sample[order]


def _plot(
    y_coord: Tensor,
    u_vel: Tensor,
    x_coord: Tensor,
    v_vel: Tensor,
    nusselt: float,
) -> None:
    """Centreline velocities and the de Vahl Davis peak values."""
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 4.2))
    axes[0].plot(u_vel.numpy(), y_coord.numpy(), color="C0", label="numerical")
    axes[0].plot(
        _U_REF, _U_AT, marker="o", color="black", label="de Vahl Davis"
    )
    axes[0].set_xlabel("u")
    axes[0].set_ylabel("y")
    axes[0].set_title("Vertical centreline")
    axes[0].legend(loc="best")
    axes[1].plot(x_coord.numpy(), v_vel.numpy(), color="C0", label="numerical")
    axes[1].plot(
        _V_AT, _V_REF, marker="o", color="black", label="de Vahl Davis"
    )
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("v")
    axes[1].set_title(f"Horizontal centreline, Nu = {nusselt:.3f}")
    axes[1].legend(loc="best")
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
