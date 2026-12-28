"""Add a turbulence closure: Prandtl's mixing length in a plane channel.

Interface
    :class:`~gridfoam.physics.turbulence.interfaces.IEddyViscosity`, the
    ``nut`` formula of an algebraic closure (physics layer). The existing
    :class:`~gridfoam.physics.turbulence.updater.EddyViscosityUpdater`
    adds the wall treatment and ``nuEff``, and
    :class:`~gridfoam.physics.turbulence.algebraic.AlgebraicTurbulence`
    turns it into an
    :class:`~gridfoam.physics.turbulence.interfaces.ITurbulenceModel`.

Plug-in point
    The flow algorithm receives its turbulence model inside a
    :class:`~gridfoam.algorithm.CouplingIteration` (algorithm layer).
    ``Runner.prepare(algorithm_factory=...)`` hands the configured
    algorithm to ``mixing_length_algorithm``, which swaps in the model
    with ``with_turbulence``; the factory runs again after a remesh, so
    the closure and its wall distance are rebuilt on the new grid. The
    YAML closure (``laminar``) only supplies the ``nut`` field. A closure
    meant to be selected from YAML instead gets a config type and a
    :class:`~gridfoam.physics.turbulence.closure.TurbulenceClosure` entry
    in :data:`~gridfoam.physics.turbulence.registry.TURBULENCE_MODELS`.

What it computes
    Uniform inflow develops between two no-slip walls with

    ``nut = l_m^2 |S|``, ``l_m = min(kappa y, c_outer delta)``,
    ``|S| = sqrt(2 S:S)``,

    where ``y`` is the wall distance and ``delta`` the channel
    half-height. Across the outlet ``nut`` rises from the wall, peaks in
    the layer and dips at the centerline, where ``|S|`` vanishes. The
    same case is run laminar for comparison: ``nuEff >= nu`` raises the
    wall friction, so the pressure drop grows.

Run from the repository root:

    uv run python -m examples.extending.turbulence_model.run
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, final, override

import torch
import yaml
from jaxtyping import Float
from torch import Tensor

from gridfoam.algorithm import Pimple, Piso, Simple
from gridfoam.algorithm.support.wall_distance import (
    wall_distance,
    wall_patch_names,
)
from gridfoam.equation.context import SolverContext
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import NUT
from gridfoam.physics.turbulence.algebraic import AlgebraicTurbulence
from gridfoam.physics.turbulence.interfaces import IEddyViscosity, NutInputs
from gridfoam.physics.turbulence.updater import EddyViscosityUpdater
from gridfoam.runner import Runner, Simulation, StepResult

_CASE = Path(__file__).resolve().parent / "case.yaml"


@final
class MixingLength(IEddyViscosity):
    """Prandtl's ``nut = l_m^2 |S|`` with an outer-layer cap.

    Parameters
    ----------
    wall_distance : Tensor
        Distance from each cell center to the nearest wall, ``(cells,)``.
    kappa : float, optional
        von Karman constant of the near-wall length ``kappa y``.
    c_outer : float, optional
        Cap ``c_outer delta`` in the core, where ``delta`` is the
        largest wall distance (the channel half-height).
    """

    def __init__(
        self,
        wall_distance: Float[Tensor, " C"],
        *,
        kappa: float = 0.41,
        c_outer: float = 0.09,
    ) -> None:
        self.length = torch.clamp(
            kappa * wall_distance, max=c_outer * float(wall_distance.max())
        )

    @override
    def evaluate(self, inputs: NutInputs) -> Float[Tensor, " C"]:
        gradient = inputs.require_gradient()
        strain = 0.5 * (gradient + gradient.transpose(-1, -2))
        magnitude = torch.sqrt(2.0 * (strain * strain).sum(dim=(-2, -1)))
        return self.length.to(magnitude) ** 2 * magnitude


@dataclass(frozen=True)
class ChannelSummary:
    """Pressure drops of both runs and the outlet ``nut`` profile.

    Attributes
    ----------
    steps : int
        SIMPLE iterations of the mixing-length run.
    pressure_drop : float
        Mean inlet pressure with the mixing length; the outlet is 0.
    laminar_pressure_drop : float
        The same of the laminar run.
    nut : tuple of float
        Outlet ``nut`` from the lower to the upper wall.
    """

    steps: int
    pressure_drop: float
    laminar_pressure_drop: float
    nut: tuple[float, ...]


def mixing_length_algorithm(case: Simulation) -> Simple | Piso | Pimple:
    """Run the configured algorithm with :class:`MixingLength`.

    Passed to ``Runner.prepare(algorithm_factory=...)``, so it runs at
    startup and again on the new grid after every remesh.

    Parameters
    ----------
    case : Simulation
        Initialized case holding the configured algorithm.

    Returns
    -------
    Simple or Piso or Pimple
        The configured algorithm correcting the mixing-length model.
    """
    algorithm = case.algorithm
    if not isinstance(algorithm, Simple | Piso | Pimple):
        raise TypeError("expected a SIMPLE, PISO or PIMPLE case")
    distance = wall_distance(case.mesh.grid, wall_patch_names(case.fields))
    model = AlgebraicTurbulence(
        EddyViscosityUpdater(
            case.config.simulator.flow_properties.turbulence,
            SolverContext(case.scheme, case.solution),
            MixingLength(distance),
            needs_gradient=True,
        )
    )
    return algorithm.with_turbulence(model)


def run(
    output_dir: Path, *, resolution: int = 8, steps: int = 400
) -> ChannelSummary:
    """Run the channel with the mixing length, then laminar.

    Parameters
    ----------
    output_dir : Path
        Directory of the snapshot files.
    resolution : int, optional
        Cells across the channel; the length gets twice as many.
    steps : int, optional
        Largest number of SIMPLE iterations of each run.

    Returns
    -------
    ChannelSummary
        Pressure drops and the outlet ``nut``.
    """
    turbulent = _run(output_dir / "mixing_length", resolution, steps, True)
    laminar = _run(output_dir / "laminar", resolution, steps, False)
    return ChannelSummary(
        steps=turbulent.index,
        pressure_drop=_inlet_pressure(turbulent),
        laminar_pressure_drop=_inlet_pressure(laminar),
        nut=tuple(_column(turbulent, turbulent.fields[NUT].data, -1).tolist()),
    )


def _run(
    output_dir: Path, resolution: int, steps: int, mixing: bool
) -> StepResult:
    """Run the channel to convergence or ``steps`` iterations."""
    data: dict[str, Any] = yaml.safe_load(_CASE.read_text())
    data["fluxel"]["root_resolution"] = [2 * resolution, resolution, 1]
    control = data["simulator"]["control"]
    control["endTime"] = steps
    control["writeInterval"] = steps
    control["output"]["output_dir"] = str(output_dir)
    runner = Runner.from_config(GridfoamConfig.model_validate(data))
    factory = mixing_length_algorithm if mixing else None
    return runner.run(runner.prepare(algorithm_factory=factory))


def _column(state: StepResult, values: Tensor, index: int) -> Tensor:
    """Values of one cell column, ordered from the lower wall."""
    centers = state.velocity.grid.cell_centers
    x_coords = torch.unique(centers[:, 0])
    column = centers[:, 0] == x_coords[index]
    order = torch.argsort(centers[column, 1])
    return values[column][order]


def _inlet_pressure(state: StepResult) -> float:
    """Mean pressure of the first cell column."""
    return float(_column(state, state.pressure.data, 0).mean())


def main() -> None:
    """Run a finer channel and print both outlet profiles."""
    output = Path(__file__).parent / "outputs"
    summary = run(output, resolution=16, steps=1000)
    nut = ", ".join(f"{value:.2e}" for value in summary.nut)
    print(
        f"steps {summary.steps}: pressure drop {summary.pressure_drop:.4f} "
        f"(laminar {summary.laminar_pressure_drop:.4f})"
    )
    print(f"outlet nut, wall to wall: {nut}")


if __name__ == "__main__":
    main()
