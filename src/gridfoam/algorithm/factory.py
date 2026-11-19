"""Build the pressure–velocity driver named in ``fvSolution``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from torch import Tensor

from gridfoam.algorithm.coupling.interfaces import ICoupledStage
from gridfoam.algorithm.interfaces import IFlowAlgorithm
from gridfoam.algorithm.pimple import Pimple
from gridfoam.algorithm.piso import Piso
from gridfoam.algorithm.simple import Simple
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.config import (
    BoussinesqConfig,
    FvSolutionConfig,
    TurbulenceConfig,
)
from gridfoam.meta.enums import EquationName
from gridfoam.meta.term_names import TermName


def make_flow_algorithm(
    scheme: IDiscretization,
    solution: ISolverProvider,
    config: FvSolutionConfig,
    *,
    turbulence_model: TurbulenceConfig | None = None,
    heat: BoussinesqConfig | None = None,
    coupled: Sequence[ICoupledStage] | None = None,
    operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
    memories: Mapping[EquationName, CrankNicolsonMemory] | None = None,
) -> IFlowAlgorithm:
    """Build the one coupling algorithm selected in ``fvSolution``.

    Laminar flow leaves ``turbulence_model`` empty. The driver then uses
    the viscosity passed in the state.

    Parameters
    ----------
    scheme : IDiscretization
        ``fvSchemes`` lookup.
    solution : ISolverProvider
        Linear solvers and relaxation factors.
    config : FvSolutionConfig
        Exactly one of ``SIMPLE``, ``PISO`` or ``PIMPLE``.
    turbulence_model : TurbulenceConfig, optional
        Model corrected after the pressure solve.
    heat : BoussinesqConfig, optional
        Buoyancy settings.
    coupled : sequence of ICoupledStage, optional
        Stages solved before the pressure equation; omitted, ``heat``
        selects the Boussinesq temperature stage.
    operators : mapping, optional
        Term weights.
    memories : mapping, optional
        Crank-Nicolson histories keyed by equation name.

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
            scheme,
            solution,
            config.SIMPLE,
            turbulence_model=turbulence_model,
            heat=heat,
            coupled=coupled,
            operators=operators,
            memories=memories,
        )
    if config.PISO is not None:
        return Piso.from_config(
            scheme,
            solution,
            config.PISO,
            turbulence_model=turbulence_model,
            heat=heat,
            coupled=coupled,
            operators=operators,
            memories=memories,
        )
    if config.PIMPLE is not None:
        return Pimple.from_config(
            scheme,
            solution,
            config.PIMPLE,
            turbulence_model=turbulence_model,
            heat=heat,
            coupled=coupled,
            operators=operators,
            memories=memories,
        )
    raise ValueError("fvSolution requires one of SIMPLE, PISO or PIMPLE")
