"""Drag and normal-force gradients for one wall of a laminar channel."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
import yaml
from torch import Tensor
from verifications._common import save_figure
from verifications._report import write_table

from gridfoam.adjoint import IterationControl
from gridfoam.meta.config import GridfoamConfig
from gridfoam.runner import FlowParameters, prepare_flow_problem

_FIGURE = Path(__file__).with_name("plots") / "derivatives.png"
_CONTROL = IterationControl(max_iterations=3000, atol=1e-12, rtol=0.0)


def _config() -> GridfoamConfig:
    """Integrate over one wall so that opposing normal forces cannot cancel."""
    data = yaml.safe_load(
        Path("examples/optimize/simple_from_yaml.yaml").read_text()
    )
    data["fluxel"]["root_resolution"] = [6, 6, 1]
    simulator = data["simulator"]
    simulator["control"]["output"]["output_dir"] = str(
        _FIGURE.parents[1] / "outputs"
    )
    simulator["post_processing"] = {
        "forceCoeff": {
            "patches": ["domain:yMinus"],
            "rho": 1.0,
            "magUInf": 1.0,
            "lRef": 1.0,
            "Aref": 1.0,
            "local_coord": {
                "drag_dir": [1, 0, 0],
                "lift_dir": [0, 1, 0],
                "center_of_rotation": [0, 0, 0],
            },
        }
    }
    return GridfoamConfig.model_validate(data)


def main() -> None:
    """Compare two independent adjoint seeds against a central difference."""
    problem = prepare_flow_problem(_config())

    def coefficients(nu: Tensor) -> Tensor:
        result = problem.solve(
            mode="adjoint",
            parameters=FlowParameters(nu=nu),
            convergence=_CONTROL,
            backward=_CONTROL,
            evaluate_forces=True,
        )
        assert result.forces is not None
        forces = result.forces.coefficients
        return torch.stack((forces.Cd, forces.Cl))

    nu = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    adjoint = torch.autograd.functional.jacobian(coefficients, nu)
    h = 1e-5
    with torch.no_grad():
        central = (coefficients(nu + h) - coefficients(nu - h)) / (2 * h)
    error = (adjoint - central).abs() / central.abs()
    print(adjoint, central, error)
    if not bool(((error < 1e-5) & (central.abs() > 1e-6)).all()):
        raise SystemExit(
            "force derivative is zero or disagrees with finite differences"
        )
    labels = ["Drag", "Lift"]
    figure, axis = plt.subplots(figsize=(6, 3))
    axis.barh(labels, error.numpy())
    axis.axvline(1e-5, color="black", linestyle=":", label="Regression limit")
    axis.set(xscale="log", xlabel="Relative derivative mismatch")
    axis.legend()
    save_figure(figure, _FIGURE)
    write_table(
        _FIGURE,
        ["Derivative", "Adjoint", "Central difference", "Relative gap"],
        [
            (name, f"{a:.7g}", f"{b:.7g}", f"{e:.3g}")
            for name, a, b, e in zip(
                labels, adjoint, central, error, strict=True
            )
        ],
    )


if __name__ == "__main__":
    main()
