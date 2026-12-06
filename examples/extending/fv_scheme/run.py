"""Replace the cell gradient behind every ``gradSchemes`` entry.

Interface
    ``IOperatorFactory`` (fv layer) builds each operator from its parsed
    scheme line. ``MidpointGradientFactory`` wraps the built-in factory,
    builds ``GaussMidpointGradient`` (an ``IGradOperator``) for ``grad``
    and delegates every other family.
Where it plugs in
    ``FvDiscretization(fv_schemes, operators=factory)``. Equations call
    ``scheme.fvc.grad(field)``; the discretisation looks up
    ``grad(<field>)`` and asks its factory for the operator, so the
    equation, physics, algorithm and runner layers use the new gradient
    unchanged. The runner receives it through
    ``Runner.prepare(scheme=...)``, which builds the models and flow
    algorithm from it.
What it computes
    The lid-driven cavity with the built-in ``Gauss linear`` gradient and
    with the midpoint gradient. On this uniform grid both give the same
    face values, so the two runs agree to round-off. The new operator is
    also exact for a linear field away from the walls.

Run from the repository root::

    uv run python -m examples.extending.fv_scheme.run
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import final, override

import torch
import yaml
from jaxtyping import Float
from torch import Tensor

from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.fields.boundary import require_boundary
from gridfoam.fv import FvDiscretization
from gridfoam.fv.factory import FiniteVolumeOperatorFactory
from gridfoam.fv.interfaces import (
    IDdtOperator,
    IDivOperator,
    IGradOperator,
    IInterpolationOperator,
    ILaplacianOperator,
    IOperatorFactory,
    ISnGradOperator,
)
from gridfoam.fv.operators.grad import gauss_gradient
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.config.scheme_lines import (
    DdtSelection,
    DivSelection,
    GradSelection,
    LaplacianSelection,
    SnGradSelection,
)
from gridfoam.meta.field_names import PRESSURE, VELOCITY
from gridfoam.runner import Runner, Simulation

_CAVITY = Path(__file__).parents[2] / "cavity" / "gridfoam" / "case.yaml"
_SLOPE = (3.0, -2.0, 0.0)


@final
class GaussMidpointGradient(IGradOperator):
    """Green-Gauss gradient with the mean of the two cells on each face.

    ``Gauss linear`` weights the owner and neighbour by distance; this
    scheme takes half of each and skips the hanging-face correction. It
    is exact for a linear field on a uniform grid.
    """

    @override
    def evaluate(self, field: CellField) -> Float[Tensor, " C *s 3"]:
        internal = field.grid.internal
        mean = 0.5 * (
            field.data[internal.owner_s] + field.data[internal.neighbour_s]
        )
        faces = require_boundary(field).psi.with_single(mean)
        return gauss_gradient(field.grid, faces)


@final
class MidpointGradientFactory(IOperatorFactory):
    """Built-in operators, except that every gradient is the midpoint one.

    The built-in factory is wrapped, not subclassed: every other family
    is delegated to it unchanged.

    Attributes
    ----------
    calls : int
        Number of gradients built, to show that the solver used them.
    """

    def __init__(self) -> None:
        self.calls = 0
        self.builtin = FiniteVolumeOperatorFactory()

    @override
    def grad(self, selection: GradSelection) -> IGradOperator:
        self.calls += 1
        return GaussMidpointGradient()

    @override
    def div(self, selection: DivSelection) -> IDivOperator:
        return self.builtin.div(selection)

    @override
    def laplacian(self, selection: LaplacianSelection) -> ILaplacianOperator:
        return self.builtin.laplacian(selection)

    @override
    def ddt(self, selection: DdtSelection) -> IDdtOperator:
        return self.builtin.ddt(selection)

    @override
    def sn_grad(self, selection: SnGradSelection) -> ISnGradOperator:
        return self.builtin.sn_grad(selection)

    @override
    def interpolation(self) -> IInterpolationOperator:
        return self.builtin.interpolation()


@dataclass(frozen=True)
class Summary:
    """Result of :func:`run`.

    Attributes
    ----------
    gradient_calls : int
        Gradients the cavity run requested from the new factory.
    velocity_difference : float
        Largest velocity difference to the ``Gauss linear`` run.
    linear_gradient_error : float
        Largest gradient error of a linear field in cells off the walls.
    """

    gradient_calls: int
    velocity_difference: float
    linear_gradient_error: float


def cavity_config(
    output_dir: Path, *, resolution: int, steps: int
) -> GridfoamConfig:
    """Load the cavity case on a ``resolution`` square grid.

    Parameters
    ----------
    output_dir : Path
        Destination of the snapshots.
    resolution : int
        Cells along each side.
    steps : int
        Time steps to run, each written.

    Returns
    -------
    GridfoamConfig
        Validated CPU case.
    """
    data = yaml.safe_load(_CAVITY.read_text())
    data["fluxel"]["root_resolution"] = [resolution, resolution, 1]
    sim = data["simulator"]
    sim["device"] = "cpu"
    control = sim["control"]
    control["endTime"] = steps * control["deltaT"]
    control["writeInterval"] = 1
    control["output"]["output_dir"] = str(output_dir)
    return GridfoamConfig.model_validate(data)


def linear_gradient_error(case: Simulation) -> float:
    """Return the gradient error of a linear pressure off the walls.

    Wall cells see the zero-gradient pressure boundary, so only cells at
    least one cell width inside the domain are compared.

    Parameters
    ----------
    case : Simulation
        Prepared case whose pressure supplies the boundary conditions.

    Returns
    -------
    float
        Largest component error of ``scheme.fvc.grad(p)``.
    """
    pressure = case.fields[PRESSURE]
    centres = pressure.grid.cell_centers
    slope = torch.tensor(_SLOPE, dtype=centres.dtype)
    linear = correct_boundary(pressure.with_data(centres @ slope + 1.0))
    gradient = case.scheme.fvc.grad(linear)
    lower, upper = centres.min(0).values, centres.max(0).values
    inside = ((centres[:, :2] > lower[:2]) & (centres[:, :2] < upper[:2])).all(
        1
    )
    return float((gradient[inside] - slope).abs().max())


def run(output_dir: Path, *, resolution: int = 8, steps: int = 3) -> Summary:
    """Run the cavity with both gradients and compare them.

    Parameters
    ----------
    output_dir : Path
        Parent of the ``builtin`` and ``midpoint`` snapshot directories.
    resolution : int, optional
        Cells along each side.
    steps : int, optional
        Time steps of each run.

    Returns
    -------
    Summary
        Gradient calls, the velocity difference and the linear error.
    """
    velocities: list[CellField] = []
    factory = MidpointGradientFactory()
    for label, operators in (("builtin", None), ("midpoint", factory)):
        config = cavity_config(
            output_dir / label, resolution=resolution, steps=steps
        )
        scheme = FvDiscretization(
            config.simulator.fv_schemes, operators=operators
        )
        runner = Runner(config)
        case = runner.prepare(scheme=scheme)
        for _state in runner.iterate(case):
            pass
        velocities.append(case.fields[VELOCITY])
    calls = factory.calls
    builtin, midpoint = velocities
    return Summary(
        gradient_calls=calls,
        velocity_difference=float((builtin.data - midpoint.data).abs().max()),
        linear_gradient_error=linear_gradient_error(case),
    )


def main() -> None:
    """Run a 20 x 20 cavity for 20 steps and print the summary."""
    print(run(Path(__file__).parent / "outputs", resolution=20, steps=20))


if __name__ == "__main__":
    main()
