"""Oscillatory cylinder forces at Re = 100 and KC = 5 in the body frame."""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from verifications._common import save_figure, set_velocity_patches
from verifications._report import write_table

from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.enums import DomainBoundaryPatch as P
from gridfoam.runner import Runner, Simulation

_FIGURE = Path(__file__).with_name("plots") / "force.png"
_PERIOD = 5.0
_STEPS = 160


def _config() -> GridfoamConfig:
    """Set up a symmetric box for a flow that reverses every half-cycle."""
    path = Path("validations/flow/cylinder/case.yaml")
    data = yaml.safe_load(path.read_text())
    mesh = data["fluxel"]
    mesh.update(
        root_resolution=[16, 16, 1],
        domain={
            "coordinate_system": "cartesian",
            "lower": [-8.0, -8.0, 0.0],
            "upper": [8.0, 8.0, 1.0],
        },
        target_level=4,
        refinement_regions=[{"min": [-2, -1, 0], "max": [2, 1, 1], "level": 3}],
    )
    simulator = data["simulator"]
    simulator["properties"]["transport"]["nu"] = 0.01
    simulator["control"].update(deltaT=_PERIOD / _STEPS, endTime=3 * _PERIOD)
    simulator["control"]["output"]["output_dir"] = (
        "validations/flow/oscillating_cylinder/outputs"
    )
    simulator["fvSchemes"]["ddtSchemes"]["default"] = "Euler"
    sol = simulator["fvSolution"]
    sol.pop("SIMPLE")
    sol["PISO"] = {
        "nCorrectors": 3,
        "nNonOrthogonalCorrectors": 1,
        "pRefCell": 0,
        "pRefValue": 0.0,
    }
    sol.pop("relaxationFactors")
    sol["solvers"]["p"].update(
        tolerance=1e-7, relTol=0.01, preconditioner="diagonal"
    )
    sol["solvers"]["U"].update(
        tolerance=1e-8, relTol=0.0, preconditioner="diagonal"
    )
    sol["solvers"]["pFinal"] = {**sol["solvers"]["p"], "relTol": 0.0}
    simulator["post_processing"]["forceCoeff"]["writeInterval"] = 1
    simulator["conditions"]["U"]["internal"] = [0.0, 0.0, 0.0]
    return GridfoamConfig.model_validate(data)


def _drive(case: Simulation, index: int, time: float) -> None:
    """Prescribe the relative stream velocity at the end of the Euler step."""
    speed = math.sin(2 * math.pi * index / _STEPS)
    set_velocity_patches(
        case, {P.X_MINUS: torch.tensor([speed, 0.0, 0.0], dtype=torch.float64)}
    )


def fit(
    phase: np.ndarray, force: np.ndarray
) -> tuple[float, float, np.ndarray]:
    """Separate drag and added mass, removing the displaced-fluid inertia."""
    speed = np.sin(phase)
    acceleration = np.cos(phase) * math.pi**2 / _PERIOD
    basis = np.column_stack((speed * abs(speed), acceleration))
    coefficients, _, rank, _ = np.linalg.lstsq(basis, force, rcond=None)
    if rank != 2:
        raise ValueError("force samples must resolve both components")
    return (
        float(coefficients[0]),
        float(coefficients[1] - 1),
        basis @ coefficients,
    )


def main() -> None:
    """Fit the third period and compare with Uzunoğlu et al., Table I."""
    values = []
    for result in Runner.from_config(_config()).iterate(before_step=_drive):
        if result.forces is None:
            raise RuntimeError("missing cylinder load")
        values.append(float(result.forces.coefficients.Cd))
    if len(values) != 3 * _STEPS:
        raise RuntimeError("expected three complete forcing cycles")
    cycles = np.arange(1, _STEPS + 1) / _STEPS
    force = np.array(values[-_STEPS:])
    drag, inertia, fitted = fit(2 * math.pi * cycles, force)
    rows = []
    for name, observed, reference in (
        ("Drag", drag, 2.10),
        ("Added mass", inertia, 1.43),
    ):
        gap = observed / reference - 1
        print(name, observed, gap)
        if not abs(gap) <= 0.20:
            raise SystemExit(f"{name} outside the 20% comparison band")
        rows.append([name, f"{observed:.3f}", reference, f"{gap:+.1%}", "±20%"])
    figure, axis = plt.subplots(figsize=(7, 3.6))
    axis.plot(cycles, force, label="Oscillatory stream")
    axis.plot(cycles, fitted, "k--", label="Morison fit")
    axis.set(xlabel="Phase (cycles)", ylabel="Streamwise force coefficient")
    axis.legend()
    save_figure(figure, _FIGURE)
    write_table(
        _FIGURE, ["Quantity", "Result", "Reference", "Gap", "Limit"], rows
    )


if __name__ == "__main__":
    main()
