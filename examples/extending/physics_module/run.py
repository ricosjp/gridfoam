"""Couple a new physical model into the flow: the mean age of air.

Interfaces implemented
    :class:`~gridfoam.equation.interfaces.IEquation` (``AgeEquation``),
    :class:`~gridfoam.algorithm.coupling.interfaces.ICoupledStage`
    (``AgeStage``) and
    :class:`~gridfoam.runner.physics_modules.IPhysicsModule`
    (``AgeModule``).

Where it plugs in
    The equation layer assembles the terms; ``WeightedEquation`` solves
    them. The algorithm layer calls the stage inside every outer
    iteration, between the momentum predictor and the pressure equation,
    and calls its ``archive`` once per time step. The runner layer asks
    each module for its stages when it builds the flow algorithm;
    ``Runner.prepare(modules=...)`` adds a user module after the
    configured ones, checks the fields it declares and allocates the
    histories of its ``memory_fields``.

What it computes
    ``ddt(age) + div(phi, age) - laplacian(D, age) = 1`` in a laminar
    PIMPLE channel. Fresh air enters with age zero. Where the inlet air
    has not arrived yet, every parcel has aged by the elapsed time, so
    the age there equals the time; near the inlet it is about ``x / U``.

Run from the repository root:

    uv run python -m examples.extending.physics_module.run
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, final, override

import torch
import yaml

from gridfoam.algorithm import CouplingState, StageResult, StepTime
from gridfoam.algorithm.coupling.interfaces import IBodyForce, ICoupledStage
from gridfoam.boundary.conditions.interfaces import BoundaryInputs
from gridfoam.boundary.correct import correct_coupled_boundary
from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import (
    SolvePass,
    SolverContext,
    TimeLevel,
)
from gridfoam.equation.interfaces import IEquation
from gridfoam.equation.weighted import WeightedEquation
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.ddt import old_time_levels
from gridfoam.linalg.performance import SolveRecord
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import PHI, FieldName, field_name
from gridfoam.meta.term_names import (
    TermName,
    UserEquationName,
    ddt_name,
    div_name,
    laplacian_name,
    source_name,
)
from gridfoam.runner import Runner
from gridfoam.runner.physics_modules import (
    FieldRequirement,
    IPhysicsModule,
    ModuleSetup,
)
from gridfoam.runner.state import CaseState
from gridfoam.utils.dimensions import dimTime

AGE = field_name("age")
_ASSET = Path(__file__).parents[3] / "assets" / "laminar" / "pimple.yaml"
_STEADY = TimeLevel()


@final
class AgeEquation(IEquation):
    """``ddt(age) + div(phi, age) - laplacian(D, age) = 1``.

    Parameters
    ----------
    scheme : IDiscretization
        ``fvSchemes`` lookup; ``div(phi,age)`` must be configured.
    phi : FaceField
        Convecting volume flux.
    diffusivity : float
        Constant diffusivity ``D``.
    """

    def __init__(
        self, scheme: IDiscretization, phi: FaceField, diffusivity: float
    ) -> None:
        self.scheme = scheme
        self.phi = phi
        self.diffusivity = diffusivity

    @property
    @override
    def name(self) -> UserEquationName:
        return UserEquationName("meanAge")

    @override
    def correct(self, field: CellField) -> CellField:
        return correct_coupled_boundary(field, BoundaryInputs(phi=self.phi))

    @override
    def assemble(
        self, field: CellField, time: TimeLevel = _STEADY
    ) -> Mapping[TermName, FvMatrix]:
        fvm = self.scheme.fvm
        terms: dict[TermName, FvMatrix] = {}
        if time.dt is not None:
            terms[ddt_name(AGE)] = time.ddt(fvm, field)
        terms[div_name(AGE, PHI)] = fvm.div(self.phi, field)
        terms[laplacian_name(AGE)] = -fvm.laplacian(self.diffusivity, field)
        # One second of ageing per second, integrated over each cell.
        terms[source_name(AGE)] = FvMatrix.zeros(field.grid, ()).add_source(
            field.grid.cell_volumes
        )
        return terms


@final
class AgeStage(ICoupledStage):
    """Archive and solve ``age`` inside each outer iteration.

    Parameters
    ----------
    context : SolverContext
        Discretization, solvers and term weights of the case.
    diffusivity : float
        Constant diffusivity ``D``.
    """

    def __init__(self, context: SolverContext, diffusivity: float) -> None:
        self.context = context
        self.diffusivity = diffusivity

    @override
    def archive(self, state: CouplingState, time: StepTime) -> CouplingState:
        # The flow archive advances the Crank-Nicolson history of ``age``
        # afterwards, because AgeModule lists it in ``memory_fields``.
        _, dt0 = time.require_transient()
        selection = self.context.scheme.ddt_scheme(AGE)
        age = state.fields[AGE].store_old_time(
            dt0, levels=old_time_levels(selection.scheme)
        )
        return state.with_fields({AGE: age})

    @override
    def solve(
        self, state: CouplingState, time: StepTime, solve_pass: SolvePass
    ) -> StageResult:
        equation = AgeEquation(self.context.scheme, state.phi, self.diffusivity)
        solved = WeightedEquation(equation, self.context.operators).solve(
            state.fields[AGE],
            self.context.solution,
            solve_pass,
            state.time_level(time),
        )
        return StageResult(
            state.with_fields({AGE: solved.field}),
            (SolveRecord(AGE, solved.performance),),
        )


@final
class AgeModule(IPhysicsModule):
    """Mean age of air as a physics module.

    Parameters
    ----------
    diffusivity : float
        Constant diffusivity ``D`` of the age equation.
    """

    def __init__(self, diffusivity: float) -> None:
        self.diffusivity = diffusivity

    @override
    def fields(self) -> Mapping[FieldName, FieldRequirement]:
        return {AGE: FieldRequirement(dimTime, (), solved=True, transient=True)}

    @override
    def memory_fields(self) -> tuple[FieldName, ...]:
        return (AGE,)

    @override
    def reported_fields(self) -> tuple[FieldName, ...]:
        return (AGE,)

    @override
    def initialize(self, state: CaseState, setup: ModuleSetup) -> CaseState:
        equation = AgeEquation(
            setup.scheme, state.fluxes[PHI], self.diffusivity
        )
        return state.with_fields({AGE: equation.correct(state.fields[AGE])})

    @override
    def coupled_stages(
        self, context: SolverContext
    ) -> tuple[ICoupledStage, ...]:
        return (AgeStage(context, self.diffusivity),)

    @override
    def body_forces(self, context: SolverContext) -> tuple[IBodyForce, ...]:
        # The age is passive: it exerts no force on the flow.
        return ()


@dataclass(frozen=True)
class AgeSummary:
    """Age along the channel after the run.

    Attributes
    ----------
    time : float
        Elapsed time.
    centerline_x : list of float
        Cell-center ``x`` of the row nearest the channel axis.
    centerline_age : list of float
        Age in those cells.
    min_age, max_age : float
        Extremes over the whole domain.
    """

    time: float
    centerline_x: list[float]
    centerline_age: list[float]
    min_age: float
    max_age: float


def _config(
    output_dir: Path, resolution: int, steps: int, dt: float
) -> GridfoamConfig:
    """Laminar PIMPLE channel with an ``age`` field and its solver."""
    data: dict[str, Any] = yaml.safe_load(_ASSET.read_text())
    data["fluxel"]["root_resolution"] = [resolution, max(resolution // 4, 2), 1]
    sim = data["simulator"]
    sim["device"] = "cpu"
    sim["control"].update(deltaT=dt, endTime=dt * steps, writeInterval=steps)
    sim["control"]["output"]["output_dir"] = str(output_dir)
    sim["fvSchemes"]["divSchemes"]["div(phi,age)"] = "Gauss upwind"
    solvers = sim["fvSolution"]["solvers"]
    solvers["age"] = solvers["ageFinal"] = dict(solvers["UFinal"])
    sim["conditions"]["age"] = {
        "dimension": "[0 0 1 0 0 0 0]",
        "internal": 0.0,
        "boundary": {
            "inlet": {
                "type": "fixedValue",
                "patches": ["domain:xMinus"],
                "value": 0.0,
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
    return GridfoamConfig.model_validate(data)


def run(
    output_dir: Path,
    *,
    resolution: int = 16,
    steps: int = 10,
    dt: float = 0.02,
    diffusivity: float = 1.0e-4,
) -> AgeSummary:
    """Run the channel with the age module and summarize the age.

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
    diffusivity : float, optional
        Diffusivity of the age equation.

    Returns
    -------
    AgeSummary
        Centerline and extreme ages at the final time.
    """
    runner = Runner.from_config(_config(output_dir, resolution, steps, dt))
    case = runner.prepare(modules=(AgeModule(diffusivity),))
    last = runner.run(case)

    age = last.fields[AGE].data
    centers = case.mesh.grid.cell_centers
    axis = 0.5 * float(centers[:, 1].max() + centers[:, 1].min())
    nearest = centers[torch.argmin((centers[:, 1] - axis).abs()), 1]
    row = torch.nonzero(centers[:, 1] == nearest).squeeze(1)
    row = row[torch.argsort(centers[row, 0])]
    return AgeSummary(
        last.time,
        centers[row, 0].tolist(),
        age[row].tolist(),
        float(age.min()),
        float(age.max()),
    )


def main() -> None:
    """Run a finer channel and print the centerline age."""
    summary = run(
        Path(__file__).parent / "outputs",
        resolution=48,
        steps=40,
        dt=0.01,
    )
    print(
        f"t = {summary.time:g}, age in [{summary.min_age:.4f}, "
        f"{summary.max_age:.4f}]"
    )
    for x, age in zip(
        summary.centerline_x, summary.centerline_age, strict=True
    ):
        print(f"x = {x:.3f}  age = {age:.4f}  x/U = {x:.4f}")


if __name__ == "__main__":
    main()
