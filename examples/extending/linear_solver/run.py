"""Precondition the pressure solve with a truncated Neumann series.

Interface
    ``IPreconditioner`` and ``IPreconditionerFactory`` (linalg layer).
    ``NeumannPreconditioner`` applies
    ``M^-1 = sum_{k=0..m} (I - D^-1 A)^k D^-1``, a few Jacobi sweeps that
    stay symmetric positive definite for a Laplacian, so PCG accepts it.
Where it plugs in
    A Krylov solver receives its preconditioner factory when it is built.
    ``NeumannSolvers`` is the solver factory of
    ``SolverProvider(fv_solution, factory=...)``: it passes the new
    factory to ``make_solver(config, preconditioner_factory=...)`` for
    PCG entries and leaves every other entry as configured. Equations
    only see ``ISolverProvider.solver(name)``, so the provider is handed
    to the runner through ``Runner.prepare(solution=...)``, which builds
    the flow algorithm from it. To choose by field name instead, pass
    any ``ISolverProvider`` that dispatches on ``name``.
What it computes
    The lid-driven cavity with the YAML ``diagonal`` preconditioner and
    with the Neumann series. Both meet the same tolerances, so the
    velocities agree, while the series needs fewer PCG iterations.

Run from the repository root::

    uv run python -m examples.extending.linear_solver.run
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import final, override

import torch
import yaml
from jaxtyping import Float
from torch import Tensor

from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.interfaces import (
    ILinearSolver,
    IPreconditioner,
    IPreconditionerFactory,
)
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.solve import make_solver
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.config.fvsolution import (
    KrylovConfig,
    KrylovSolverConfig,
    SolverConfig,
)
from gridfoam.meta.enums import SolverType
from gridfoam.meta.field_names import PRESSURE, VELOCITY
from gridfoam.runner import Runner

_CAVITY = Path(__file__).parents[2] / "cavity" / "gridfoam" / "case.yaml"


@final
class NeumannPreconditioner(IPreconditioner):
    """Truncated Neumann series of the Jacobi iteration.

    Parameters
    ----------
    system : LduSystem
        Scalar system to precondition.
    order : int
        Highest power ``m`` of ``I - D^-1 A``; ``0`` is Jacobi.
    """

    def __init__(self, system: LduSystem, order: int) -> None:
        self._system = system.without_grad()
        diag = self._system.diag
        self._reciprocal = torch.where(diag != 0, 1 / diag, 0.0)
        self._order = order

    @override
    def apply(self, residual: Float[Tensor, " C"]) -> Float[Tensor, " C"]:
        jacobi = self._reciprocal * residual
        step = jacobi
        for _ in range(self._order):
            step = jacobi + step - self._reciprocal * self._system.amul(step)
        return step

    @override
    def apply_transpose(
        self, residual: Float[Tensor, " C"]
    ) -> Float[Tensor, " C"]:
        jacobi = self._reciprocal * residual
        step = jacobi
        for _ in range(self._order):
            step = jacobi + step - self._reciprocal * self._system.tmul(step)
        return step


@final
@dataclass(frozen=True)
class NeumannPreconditionerFactory(IPreconditionerFactory):
    """Build a :class:`NeumannPreconditioner` for every Krylov system.

    Attributes
    ----------
    order : int
        Highest power of the series.
    """

    order: int = 2

    @override
    def make(
        self, system: LduSystem, matrix: FvMatrix, config: KrylovConfig
    ) -> IPreconditioner:
        return NeumannPreconditioner(system, self.order)


@final
@dataclass(frozen=True)
class NeumannSolvers:
    """Solver factory: PCG with the Neumann series, otherwise ``fvSolution``.

    Attributes
    ----------
    order : int
        Highest power of the series.
    """

    order: int = 2

    def __call__(self, config: SolverConfig) -> ILinearSolver:
        """Build the solver of one ``fvSolution`` entry.

        Parameters
        ----------
        config : SolverConfig
            Entry selected for a field.

        Returns
        -------
        ILinearSolver
            PCG preconditioned by the Neumann series, or the solver the
            entry configures.
        """
        if (
            isinstance(config, KrylovSolverConfig)
            and config.solver is SolverType.PCG
        ):
            factory = NeumannPreconditionerFactory(self.order)
            return make_solver(config, preconditioner_factory=factory)
        return make_solver(config)


@dataclass(frozen=True)
class Run:
    """Velocity and pressure-solve statistics of one cavity run.

    Attributes
    ----------
    velocity : Tensor
        Final cell velocity.
    pressure_iterations : int
        PCG iterations summed over every pressure solve.
    pressure_converged : bool
        Whether every pressure solve met its tolerance.
    """

    velocity: Tensor
    pressure_iterations: int
    pressure_converged: bool


@dataclass(frozen=True)
class Summary:
    """Result of :func:`run`.

    Attributes
    ----------
    diagonal : Run
        Run with the ``diagonal`` preconditioner from the YAML.
    neumann : Run
        Run with the Neumann series.
    """

    diagonal: Run
    neumann: Run

    @property
    def velocity_difference(self) -> float:
        """Largest velocity difference between the two runs."""
        return float(
            (self.diagonal.velocity - self.neumann.velocity).abs().max()
        )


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


def simulate(config: GridfoamConfig, solution: SolverProvider) -> Run:
    """Run the case and collect its pressure solves.

    Parameters
    ----------
    config : GridfoamConfig
        Validated case.
    solution : SolverProvider
        Linear solvers of the run.

    Returns
    -------
    Run
        Final velocity and pressure-solve statistics.
    """
    runner = Runner(config)
    case = runner.prepare(solution=solution)
    pressure = [
        record.performance
        for state in runner.iterate(case)
        for record in state.records
        if record.name == PRESSURE
    ]
    return Run(
        case.fields[VELOCITY].data,
        sum(performance.n_iterations for performance in pressure),
        all(performance.converged for performance in pressure),
    )


def run(
    output_dir: Path, *, resolution: int = 16, steps: int = 3, order: int = 2
) -> Summary:
    """Run the cavity with both preconditioners.

    Parameters
    ----------
    output_dir : Path
        Parent of the ``diagonal`` and ``neumann`` snapshot directories.
    resolution : int, optional
        Cells along each side.
    steps : int, optional
        Time steps of each run.
    order : int, optional
        Highest power of the Neumann series.

    Returns
    -------
    Summary
        Both runs.
    """
    runs = {}
    for label, factory in (
        ("diagonal", make_solver),
        ("neumann", NeumannSolvers(order)),
    ):
        config = cavity_config(
            output_dir / label, resolution=resolution, steps=steps
        )
        solution = SolverProvider(config.simulator.fv_solution, factory=factory)
        runs[label] = simulate(config, solution)
    return Summary(runs["diagonal"], runs["neumann"])


def main() -> None:
    """Run a 40 x 40 cavity for 10 steps and print the iteration counts."""
    summary = run(Path(__file__).parent / "outputs", resolution=40, steps=10)
    print(
        f"pressure PCG iterations: diagonal "
        f"{summary.diagonal.pressure_iterations}, Neumann "
        f"{summary.neumann.pressure_iterations}; max |dU| "
        f"{summary.velocity_difference:.2e}"
    )


if __name__ == "__main__":
    main()
