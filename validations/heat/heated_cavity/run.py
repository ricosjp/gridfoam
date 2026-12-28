"""Differentially heated square cavity at Ra = 1e3, 1e4 and 1e5.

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

Reference at Ra = 1e3, Pr = 0.71:

* mean Nusselt number 1.118
* maximum horizontal velocity 3.649 at y = 0.813
* maximum vertical velocity 3.697 at x = 0.178

The peak positions are checked as well as the values: reversing gravity
mirrors the circulation and leaves Nu and both peak values unchanged,
but moves the peaks to y = 0.187 and x = 0.822.

Run from the repository root:

    uv run python -m validations.heat.heated_cavity.run
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
import yaml
from torch import Tensor
from verifications._common import save_figure
from verifications._report import write_table

from gridfoam.core.fields import CellField
from gridfoam.fv.operators.sn_grad import sn_grad
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.meta.field_names import TEMPERATURE
from gridfoam.runner import Runner, StepResult

_N = 32
# Ra, mean Nu, peak u, y of peak u, peak v, x of peak v.
_REFERENCES = (
    (1000, 1.118, 3.649, 0.813, 3.697, 0.178),
    (10000, 2.243, 16.178, 0.823, 19.617, 0.119),
    (100000, 4.519, 34.73, 0.855, 68.59, 0.066),
)
_PLACE = 0.05
_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "centerlines.png"


def main() -> None:
    """Check heat transfer and circulation at three Rayleigh numbers."""
    figure, axes = plt.subplots(3, 2, figsize=(8.4, 9.2), layout="constrained")
    rows = []
    for pair, ref in zip(axes, _REFERENCES, strict=True):
        ra, nu_ref, u_ref, u_at, v_ref, v_at = ref
        state = _run(ra)
        nu = _hot_nusselt(state.fields[TEMPERATURE])
        y, u = _band(state.velocity, along=1, component=0)
        x, v = _band(state.velocity, along=0, component=1)
        for axis, coord, speed, location, peak, component in (
            (pair[0], y, u, u_at, u_ref, "u"),
            (pair[1], x, v, v_at, v_ref, "v"),
        ):
            if not (
                abs(float(speed.max()) / peak - 1) <= 0.1
                and abs(float(coord[speed.argmax()]) - location) <= _PLACE
            ):
                raise SystemExit(f"peak {component} missed at Ra={ra}")
            if component == "u":
                axis.plot(speed, y)
                axis.plot(peak, location, "ko")
                axis.set(
                    xlabel="u",
                    ylabel="y",
                    title=f"Ra = {ra:,}   ·   Nu = {nu:.3f}",
                )
            else:
                axis.plot(coord, speed)
                axis.plot(location, peak, "ko")
                axis.set(xlabel="x", ylabel="v", title="Horizontal centerline")
        if not state.converged or not abs(nu / nu_ref - 1) <= 0.05:
            raise SystemExit(f"convergence or heat transfer failed at Ra={ra}")
        rows.append(
            [
                ra,
                state.index,
                f"{nu:.4f}",
                nu_ref,
                f"{nu / nu_ref - 1:+.2%}",
                f"{float(u.max()):.3f}",
                f"{float(v.max()):.3f}",
            ]
        )
        print(rows[-1])
    save_figure(figure, _PLOT)
    write_table(
        _PLOT,
        ["Ra", "Steps", "Nu", "Reference Nu", "Nu gap", "Peak u", "Peak v"],
        rows,
    )


def _run(ra: int) -> StepResult:
    """Vary only gravity and isolate each run's outputs."""
    data = yaml.safe_load(_CASE.read_text())
    simulator = data["simulator"]
    simulator["properties"]["boussinesq"]["g"][1] = -0.71 * ra
    simulator["control"]["output"]["output_dir"] = str(
        _HERE / "outputs" / str(ra)
    )
    return Runner.from_config(GridfoamConfig.model_validate(data)).run()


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
    """Center-band velocity, averaged across the two cells nearest 0.5."""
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


if __name__ == "__main__":
    main()
