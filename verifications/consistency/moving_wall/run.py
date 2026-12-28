"""A translating prism should not disturb a stream moving at the same speed."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from verifications._common import save_figure
from verifications._report import write_table

from gridfoam.fv.operators.div import gauss_div
from gridfoam.fv.operators.grad import grad
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.enums import GradScheme
from gridfoam.meta.field_names import NU_EFF, PHI, VELOCITY
from gridfoam.post.forces.integration import integrate_forces
from gridfoam.runner import Runner, Simulation

_FIGURE = Path(__file__).with_name("plots") / "motion.png"


def prepare(mode: str, output: Path) -> Simulation:
    """Set the prism velocity equal to the uniform incoming flow."""
    data = yaml.safe_load(
        Path(f"examples/dynamic_motions/{mode}/config.yaml").read_text()
    )
    sim = data["simulator"]
    sim["conditions"]["U"]["boundary"]["wall"]["value"] = [1.0, 0.0, 0.0]
    sim["control"]["output"]["output_dir"] = str(output)
    return Runner.from_config(GridfoamConfig.model_validate(data)).prepare()


def measure(mode: str) -> np.ndarray:
    """Measure continuity and spurious load immediately after each move."""
    case = prepare(mode, _FIGURE.parents[1] / "outputs" / mode)
    values = []
    for step in range(1, 21):
        displacement = step * 0.01
        grid = case.remesh(translation=(displacement, 0.0, 0.0))
        velocity = case.fields[VELOCITY]
        u = velocity.data
        loads = integrate_forces(
            list(grid.patches["_default"]),
            case.fields[case.pressure_name],
            velocity,
            case.fields[NU_EFF],
            grad(velocity, GradScheme.GAUSS_LINEAR),
            rho=1.0,
            center=torch.zeros(3, dtype=grid.dtype),
            surface_integration=True,
        )
        continuity = gauss_div(grid, case.state.fluxes[PHI])
        values.append(
            (
                displacement,
                float((u - u.new_tensor([1.0, 0.0, 0.0])).abs().max()),
                float(continuity.abs().max()),
                float(loads.force[0]),
                float(loads.force[1]),
            )
        )
    return np.array(values)


def main() -> None:
    """Check uniform transport, local conservation, loads and load jumps."""
    figure, axes = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    rows = []
    for mode, marker in (("update_ib", "o"), ("remesh", "s")):
        samples = measure(mode)
        peak = np.abs(samples[:, 1:]).max(axis=0)
        jump = np.abs(np.diff(samples[:, 3:], axis=0)).max()
        values = (peak[0], peak[1], max(peak[2:]), jump)
        print(mode, values)
        if not np.all(np.array(values) < 1e-7):
            raise SystemExit(f"{mode} disturbed uniform flow")
        rows.append([mode, *(f"{v:.2g}" for v in values)])
        for axis, index in zip(axes, (2, 3), strict=True):
            axis.plot(
                samples[:, 0],
                samples[:, index],
                label=mode,
                marker=marker,
                fillstyle="none",
            )
    axes[0].set_ylabel("Max |div U|")
    axes[0].legend()
    axes[1].set(xlabel="Displacement", ylabel="Streamwise force")
    save_figure(figure, _FIGURE)
    write_table(
        _FIGURE,
        [
            "Grid update",
            "Velocity error",
            "Max divergence",
            "Peak load",
            "Max jump",
        ],
        rows,
    )


if __name__ == "__main__":
    main()
