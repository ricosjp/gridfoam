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


def _sample(case: Simulation) -> tuple[float, float, float, float]:
    """Measure velocity error, flux divergence and both force components."""
    velocity = case.fields[VELOCITY]
    grid = velocity.grid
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
    continuity = gauss_div(grid, case.fluxes[PHI])
    return (
        float((u - u.new_tensor([1.0, 0.0, 0.0])).abs().max()),
        float(continuity.abs().max()),
        float(loads.force[0]),
        float(loads.force[1]),
    )


def measure(mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample the same moving prism before and after each PISO step."""
    case = prepare(mode, _FIGURE.parents[1] / "outputs" / mode)
    dt = case.config.simulator.control.delta_t
    positions = np.arange(1, 21) * dt
    transferred, corrected = [], []
    for index, position in enumerate(positions, start=1):
        time = float(position)
        case.remesh(translation=(time, 0.0, 0.0))
        transferred.append(_sample(case))
        step = case.step(index, time, dt, dt)
        solves = [r for r in step.records if r.name == case.pressure_name]
        if not solves or not all(r.performance.converged for r in solves):
            raise RuntimeError(f"{mode} pressure failed at step {index}")
        corrected.append(_sample(case))
    return positions, np.array(transferred), np.array(corrected)


def main() -> None:
    """Check uniform transport, local conservation, loads and load jumps."""
    figure, axes = plt.subplots(
        2, 2, figsize=(8, 5), sharex=True, sharey="row", layout="constrained"
    )
    rows = []
    for mode, marker in (("update_ib", "o"), ("remesh", "s")):
        positions, transferred, corrected = measure(mode)
        for column, (stage, samples) in enumerate(
            (("After transfer", transferred), ("After PISO", corrected))
        ):
            peak = np.abs(samples).max(axis=0)
            jump = np.abs(np.diff(samples[:, 2:], axis=0)).max()
            values = (peak[0], peak[1], max(peak[2:]), jump)
            print(mode, stage, values)
            if not np.all(np.array(values) < 1e-7):
                raise SystemExit(f"{mode} disturbed uniform flow ({stage})")
            rows.append([mode, stage, *(f"{v:.2g}" for v in values)])
            axes[0, column].set_title(stage)
            for axis, index in zip(axes[:, column], (1, 2), strict=True):
                axis.plot(
                    positions,
                    samples[:, index],
                    label=mode,
                    marker=marker,
                    markersize=4,
                    linewidth=1.2,
                    fillstyle="none",
                )
                axis.grid(alpha=0.25)
    axes[0, 0].set_ylabel("Max |div U|")
    axes[1, 0].set_ylabel("Streamwise force")
    axes[0, 1].legend(loc="upper right")
    for axis in axes[1]:
        axis.set_xlabel("Displacement")
        axis.set_xticks([0.01, 0.05, 0.10, 0.15, 0.20])
    save_figure(figure, _FIGURE)
    write_table(
        _FIGURE,
        [
            "Grid update",
            "Stage",
            "Velocity error",
            "Max divergence",
            "Peak load",
            "Max jump",
        ],
        rows,
    )


if __name__ == "__main__":
    main()
