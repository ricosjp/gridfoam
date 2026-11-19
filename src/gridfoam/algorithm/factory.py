"""Build the pressure–velocity driver named in ``fvSolution``."""

from __future__ import annotations

from collections.abc import Sequence

from gridfoam.algorithm.coupling.interfaces import ICoupledStage
from gridfoam.algorithm.interfaces import IFlowAlgorithm
from gridfoam.algorithm.pimple import Pimple
from gridfoam.algorithm.piso import Piso
from gridfoam.algorithm.simple import Simple
from gridfoam.equation.context import SolverContext
from gridfoam.meta.config import (
    BoussinesqConfig,
    FvSolutionConfig,
    TurbulenceConfig,
)


def make_flow_algorithm(
    context: SolverContext,
    config: FvSolutionConfig,
    *,
    turbulence_model: TurbulenceConfig | None = None,
    heat: BoussinesqConfig | None = None,
    coupled: Sequence[ICoupledStage] | None = None,
) -> IFlowAlgorithm:
    """Build the one coupling algorithm selected in ``fvSolution``.

    Laminar flow leaves ``turbulence_model`` empty. The driver then uses
    the viscosity passed in the state.

    Parameters
    ----------
    context : SolverContext
        Discretisation, solvers, term weights and Crank-Nicolson histories.
    config : FvSolutionConfig
        Exactly one of ``SIMPLE``, ``PISO`` or ``PIMPLE``.
    turbulence_model : TurbulenceConfig, optional
        Model corrected after the pressure solve.
    heat : BoussinesqConfig, optional
        Buoyancy settings.
    coupled : sequence of ICoupledStage, optional
        Stages solved before the pressure equation; omitted, ``heat``
        selects the Boussinesq temperature stage.

    Returns
    -------
    IFlowAlgorithm
        The selected driver.

    Raises
    ------
    ValueError
        ``fvSolution`` names none of the three algorithms.
    """
    if config.SIMPLE is not None:
        return Simple.from_config(
            context,
            config.SIMPLE,
            turbulence_model=turbulence_model,
            heat=heat,
            coupled=coupled,
        )
    if config.PISO is not None:
        return Piso.from_config(
            context,
            config.PISO,
            turbulence_model=turbulence_model,
            heat=heat,
            coupled=coupled,
        )
    if config.PIMPLE is not None:
        return Pimple.from_config(
            context,
            config.PIMPLE,
            turbulence_model=turbulence_model,
            heat=heat,
            coupled=coupled,
        )
    raise ValueError("fvSolution requires one of SIMPLE, PISO or PIMPLE")
