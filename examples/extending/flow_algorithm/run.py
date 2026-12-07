"""Replace the pressure–velocity driver: transport in a frozen flow.

Interface implemented
    :class:`~gridfoam.algorithm.IFlowAlgorithm` (``FrozenFlow``).

Where it plugs in
    The runner layer calls ``Simulation.algorithm.step`` once per time
    step with a :class:`~gridfoam.algorithm.CouplingState` and an
    ``after_pressure`` hook that solves the ``afterPressure`` user
    equations. ``Runner.prepare(algorithm_factory=...)`` builds any other
    implementation in place of the configured SIMPLE, PISO or PIMPLE
    driver, at startup and again after every remesh.

What it computes
    ``FrozenFlow`` keeps velocity, pressure and flux as they are and only
    calls the hook, so a user scalar is carried by a prescribed flow
    without solving momentum or pressure. In a uniform channel flow the
    scalar entering through the inlet piles up behind a front moving at
    the flow speed; its volume integral grows by the inlet flux per unit
    time.

Run from the repository root:

    uv run python -m examples.extending.flow_algorithm.run
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, final, override

import torch
import yaml

from gridfoam.algorithm import (
    AlgorithmResult,
    CouplingState,
    IAfterPressureCorrection,
    IFlowAlgorithm,
    StepTime,
)
from gridfoam.equation.context import SolvePass
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.enums import DomainBoundaryPatch, SolverGradMode
from gridfoam.meta.field_names import PHI, PRESSURE, VELOCITY, field_name
from gridfoam.runner import Runner

SCALAR = field_name("c")
_ASSET = Path(__file__).parents[3] / "assets" / "laminar" / "pimple.yaml"


@final
class FrozenFlow(IFlowAlgorithm):
    """Keep the flow fixed and run only the after-pressure hook.

    Old time levels of the flow are not stored: nothing here reads them.
    User scalars are archived by the runner before the algorithm runs.
    """

    @override
    def step(
        self,
        state: CouplingState,
        time: StepTime,
        *,
        after_pressure: IAfterPressureCorrection | None = None,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    ) -> AlgorithmResult:
        if after_pressure is None:
            return AlgorithmResult(state, (), converged=True, n_iterations=1)
        # One pass per step, so it is also the final one.
        solve_pass = SolvePass(final=True, grad_mode=grad_mode)
        result = after_pressure.apply(state, solve_pass)
        return AlgorithmResult(
            result.state, result.records, converged=True, n_iterations=1
        )


@dataclass(frozen=True)
class FrozenFlowSummary:
    """Scalar and flow after the run.

    Attributes
    ----------
    time : float
        Elapsed time.
    scalar_volume : float
        Volume integral of the scalar.
    inlet_flux : float
        Volume flux through the inlet.
    flow_unchanged : bool
        Velocity, pressure and ``phi`` equal their initial values.
    solved : tuple of str
        Names of the linear solves of the last step.
    """

    time: float
    scalar_volume: float
    inlet_flux: float
    flow_unchanged: bool
    solved: tuple[str, ...]


def _config(
    output_dir: Path, resolution: int, steps: int, dt: float
) -> GridfoamConfig:
    """Laminar channel with an ``afterPressure`` scalar ``c``."""
    data: dict[str, Any] = yaml.safe_load(_ASSET.read_text())
    data["fluxel"]["root_resolution"] = [resolution, max(resolution // 4, 2), 1]
    sim = data["simulator"]
    sim["device"] = "cpu"
    sim["control"].update(deltaT=dt, endTime=dt * steps, writeInterval=steps)
    sim["control"]["output"]["output_dir"] = str(output_dir)
    sim["fvSchemes"]["divSchemes"]["div(phi,c)"] = "Gauss upwind"
    # Pure upwind convection is a triangular matrix, which DILU inverts.
    sim["fvSolution"]["solvers"]["c"] = {
        "solver": "PBiCGStab",
        "preconditioner": "DILU",
        "tolerance": 1.0e-10,
        "relTol": 0.0,
    }
    sim["conditions"]["c"] = {
        "dimension": "[0 0 0 0 0 0 0]",
        "internal": 0.0,
        "boundary": {
            "inlet": {
                "type": "fixedValue",
                "patches": ["domain:xMinus"],
                "value": 1.0,
            },
            "rest": {
                "type": "zeroGradient",
                "patches": [
                    "domain:xPlus",
                    "domain:yMinus",
                    "domain:yPlus",
                    "domain:zMinus",
                    "domain:zPlus",
                ],
            },
        },
    }
    sim["equations"] = [
        {
            "name": "tracer",
            "field": "c",
            "type": "scalarTransport",
            "stage": "afterPressure",
            "is_transient": True,
            "flux": "phi",
            "diffusivity": {"type": "constant", "value": 0.0},
            "source": 0.0,
        }
    ]
    return GridfoamConfig.model_validate(data)


def run(
    output_dir: Path,
    *,
    resolution: int = 16,
    steps: int = 10,
    dt: float = 0.02,
) -> FrozenFlowSummary:
    """Carry the tracer through the frozen initial channel flow.

    Parameters
    ----------
    output_dir : Path
        Directory of the snapshots.
    resolution : int, optional
        Cells along the channel.
    steps : int, optional
        Number of time steps.
    dt : float, optional
        Time step.

    Returns
    -------
    FrozenFlowSummary
        Tracer integral, inlet flux and whether the flow stayed fixed.
    """
    runner = Runner.from_config(_config(output_dir, resolution, steps, dt))
    case = runner.prepare(algorithm_factory=lambda _case: FrozenFlow())
    initial = dict(case.fields), case.fluxes[PHI]
    last = runner.run(case)

    grid = case.mesh.grid
    unchanged = all(
        torch.equal(last.fields[name].data, initial[0][name].data)
        for name in (VELOCITY, PRESSURE)
    ) and torch.equal(last.phi.pack(), initial[1].pack())
    (inlet,) = grid.patches[DomainBoundaryPatch.X_MINUS]
    return FrozenFlowSummary(
        last.time,
        float((last.fields[SCALAR].data * grid.cell_volumes).sum()),
        -float(last.phi.on_patch(inlet).sum()),
        unchanged,
        tuple(record.name for record in last.records),
    )


def main() -> None:
    """Run a finer channel and compare the tracer with the inflow."""
    summary = run(
        Path(__file__).parent / "outputs",
        resolution=48,
        steps=40,
        dt=0.01,
    )
    print(f"t = {summary.time:g}, solves per step: {summary.solved}")
    print(f"flow unchanged: {summary.flow_unchanged}")
    print(
        f"tracer volume {summary.scalar_volume:.6e} vs inflow "
        f"{summary.inlet_flux * summary.time:.6e}"
    )


if __name__ == "__main__":
    main()
