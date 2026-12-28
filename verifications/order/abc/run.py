"""Velocity and pressure convergence of periodic ABC flow."""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor
from verifications._common import save_figure
from verifications._report import write_table
from verifications.order.taylor_green.run import _config

from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import VELOCITY
from gridfoam.runner import Runner

_FIGURE = Path(__file__).with_name("plots") / "convergence.png"
_NU = 0.1
_END = 0.25
_CELLS = (8, 12, 16)


def exact(points: Tensor, time: float) -> tuple[Tensor, Tensor]:
    """Return a Beltrami field with p equal to minus the kinetic energy."""
    x, y, z = points.unbind(dim=1)
    velocity = torch.stack(
        (z.sin() + y.cos(), x.sin() + z.cos(), y.sin() + x.cos()), dim=1
    ) * math.exp(-_NU * time)
    return velocity, -0.5 * velocity.square().sum(1)


def measure(n: int) -> tuple[float, float]:
    """March a periodic cube to the same end time on every mesh."""
    data = _config(n, "PISO", "backward", _END / n, _NU).model_dump(
        by_alias=True
    )
    grid = data["fluxel"]
    grid["domain"]["upper"] = [2 * math.pi] * 3
    grid["root_resolution"] = [n] * 3
    grid["periodic"] = [True] * 3
    simulator = data["simulator"]
    simulator["control"]["endTime"] = _END
    simulator["control"]["output"]["output_dir"] = str(
        _FIGURE.parents[1] / "outputs" / str(n)
    )
    for field in simulator["conditions"].values():
        field["boundary"] = {}
    runner = Runner.from_config(GridfoamConfig.model_validate(data))
    case = runner.prepare()
    points = case.mesh.grid.cell_centers
    u, p = exact(points, 0)
    case.state = case.state.with_fields(
        {
            VELOCITY: case.fields[VELOCITY].with_data(u),
            case.pressure_name: case.fields[case.pressure_name].with_data(p),
        }
    ).with_initial_flow(case.pressure_name)
    result = runner.run(case)
    u, p = exact(points, _END)
    dp = result.pressure.data - p
    return (
        float((result.velocity.data - u).square().sum(1).mean().sqrt()),
        float((dp - dp.mean()).square().mean().sqrt()),
    )


def main() -> None:
    """Compare velocity magnitude errors and pressure modulo a constant."""
    errors = np.array([measure(n) for n in _CELLS])
    h = 2 * math.pi / np.array(_CELLS)
    orders = np.log(errors[0] / errors[-1]) / math.log(h[0] / h[-1])
    print(errors, orders)
    figure, axis = plt.subplots(figsize=(6, 4))
    for values, name, order, marker in zip(
        errors.T, ("Velocity", "Pressure"), orders, ("o", "s"), strict=True
    ):
        axis.loglog(
            h, values, marker=marker, label=f"{name} (order {order:.2f})"
        )
    axis.loglog(h, errors[0, 0] * (h / h[0]) ** 2, "k:", label="Slope 2")
    axis.set(xlabel="Cell width h", ylabel="RMS error")
    axis.legend()
    save_figure(figure, _FIGURE)
    write_table(
        _FIGURE,
        ["Cells per axis", "Velocity RMS", "Pressure RMS"],
        [
            (n, f"{u:.3g}", f"{p:.3g}")
            for n, (u, p) in zip(_CELLS, errors, strict=True)
        ],
    )
    if not (np.isfinite(errors).all() and (orders > 1.5).all()):
        raise SystemExit("ABC errors do not fall under refinement")


if __name__ == "__main__":
    main()
