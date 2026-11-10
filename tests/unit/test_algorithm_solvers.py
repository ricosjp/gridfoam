"""SIMPLE, PISO and PIMPLE keep the solvers named in ``fvSolution``.

``make_flow_algorithm`` builds each driver from a scheme and a
``SolverProvider``. The provider's final lookup selects ``pFinal``.
``step`` forwards ``SolverGradMode`` into the coupling iteration; the
mode is not stored on the solver.
"""

from __future__ import annotations

from typing import cast

import pytest
from tests.helpers import make_grid

from gridfoam.algorithm.coupling.iteration import IterationResult
from gridfoam.algorithm.factory import make_flow_algorithm
from gridfoam.algorithm.pimple import Pimple
from gridfoam.algorithm.piso import Piso
from gridfoam.algorithm.simple import Simple
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.core.fields import CellField, FaceField
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.krylov import PBiCgStabSolver, PcgSolver
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import FvSchemesConfig, FvSolutionConfig
from gridfoam.meta.enums import PreconditionerType, SolverGradMode, SolverType
from gridfoam.meta.field_names import PHI, PRESSURE, VELOCITY
from gridfoam.utils.dimensions import (
    dimKinematicPressure,
    dimVelocity,
    dimVolumetricFlux,
)


class _RecordingIteration:
    """Iteration stand-in that records the forwarded gradient mode."""

    def __init__(self) -> None:
        self.modes: list[SolverGradMode] = []

    def run(
        self,
        state: CouplingState,
        time: StepTime,
        *,
        final: bool = False,
        after_pressure: object = None,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    ) -> IterationResult:
        """Record ``grad_mode`` and return ``state`` unchanged.

        Parameters
        ----------
        state : CouplingState
            Fields passed into the iteration.
        time : StepTime
            Unused time data.
        final : bool, optional
            Unused final-iteration flag.
        after_pressure : object, optional
            Unused pressure hook.
        grad_mode : SolverGradMode, optional
            Mode forwarded by the algorithm step.

        Returns
        -------
        IterationResult
            ``state`` and an empty solve list.
        """
        del time, final, after_pressure
        self.modes.append(grad_mode)
        return IterationResult(state, [])


def _solution(kind: str) -> FvSolutionConfig:
    """``fvSolution`` whose field solvers differ by name and tolerance.

    Parameters
    ----------
    kind : str
        ``SIMPLE``, ``PISO`` or ``PIMPLE``.

    Returns
    -------
    FvSolutionConfig
        One coupling algorithm and solvers for ``U``, ``p`` and ``pFinal``.
    """
    solvers = {
        "U": {
            "solver": SolverType.PBICG_STAB,
            "preconditioner": PreconditionerType.DIAGONAL,
            "tolerance": 1e-5,
        },
        "p": {
            "solver": SolverType.PCG,
            "preconditioner": PreconditionerType.NONE,
            "tolerance": 1e-6,
        },
        "pFinal": {
            "solver": SolverType.PCG,
            "preconditioner": PreconditionerType.DIC,
            "tolerance": 1e-8,
        },
    }
    algorithms = {
        "SIMPLE": {"SIMPLE": {"nNonOrthogonalCorrectors": 0}},
        "PISO": {"PISO": {"nCorrectors": 1, "nNonOrthogonalCorrectors": 0}},
        "PIMPLE": {
            "PIMPLE": {
                "nCorrectors": 1,
                "nOuterCorrectors": 1,
                "nNonOrthogonalCorrectors": 0,
            }
        },
    }
    return FvSolutionConfig.model_validate(
        {"solvers": solvers, **algorithms[kind]}
    )


def _scheme() -> FvDiscretization:
    """Discretisation whose time scheme is Euler.

    Returns
    -------
    FvDiscretization
        Scheme table with ``ddtSchemes.default`` set to Euler.
    """
    config = FvSchemesConfig.model_validate(
        {"ddtSchemes": {"default": "Euler"}}
    )
    return FvDiscretization(config)


def _algorithm(kind: str) -> tuple[Simple | Piso | Pimple, SolverProvider]:
    """Build one driver and the provider it stores.

    Parameters
    ----------
    kind : str
        ``SIMPLE``, ``PISO`` or ``PIMPLE``.

    Returns
    -------
    algorithm : Simple or Piso or Pimple
        Driver from :func:`make_flow_algorithm`.
    provider : SolverProvider
        Provider passed into that driver.
    """
    config = _solution(kind)
    provider = SolverProvider(config)
    algorithm = cast(
        Simple | Piso | Pimple,
        make_flow_algorithm(_scheme(), provider, config),
    )
    return algorithm, provider


def _state() -> CouplingState:
    """Zero velocity, pressure and flux on a tiny grid.

    Returns
    -------
    CouplingState
        Fields large enough for a substituted iteration.
    """
    grid = make_grid((2, 2, 1))
    return CouplingState(
        CellField.zeros(grid, dimVelocity, (3,), name=VELOCITY),
        CellField.zeros(grid, dimKinematicPressure, name=PRESSURE),
        FaceField.zeros(grid, dimVolumetricFlux, name=PHI),
        1.0,
    )


@pytest.mark.parametrize("kind", ["SIMPLE", "PISO", "PIMPLE"])
def test_algorithm_uses_the_solvers_named_in_fvsolution(kind: str) -> None:
    """Momentum and pressure stages share the provider from ``fvSolution``."""
    algorithm, provider = _algorithm(kind)
    expected = {"SIMPLE": Simple, "PISO": Piso, "PIMPLE": Pimple}[kind]
    assert isinstance(algorithm, expected)
    assert algorithm.iteration.predictor.solution is provider
    assert algorithm.iteration.pressure.solution is provider

    velocity = provider.solver("U")
    pressure = provider.solver("p")
    final = provider.solver("p", final=True)
    assert isinstance(velocity, PBiCgStabSolver)
    assert isinstance(pressure, PcgSolver)
    assert isinstance(final, PcgSolver)
    assert pressure.config.preconditioner is PreconditionerType.NONE
    assert pressure.config.tolerance == pytest.approx(1e-6)
    assert final.config.preconditioner is PreconditionerType.DIC
    assert final.config.tolerance == pytest.approx(1e-8)


@pytest.mark.parametrize("kind", ["SIMPLE", "PISO", "PIMPLE"])
def test_step_forwards_solver_grad_mode(kind: str) -> None:
    """``step(..., grad_mode=)`` is the mode the iteration receives."""
    algorithm, _provider = _algorithm(kind)
    recording = _RecordingIteration()
    algorithm.iteration = recording  # pyright: ignore[reportAttributeAccessIssue]
    time = StepTime.steady() if kind == "SIMPLE" else StepTime.transient(0.1)
    algorithm.step(_state(), time, grad_mode=SolverGradMode.UNROLLED)
    assert recording.modes == [SolverGradMode.UNROLLED]
