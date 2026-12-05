"""Coupling algorithms (how the run advances).

Drivers (one level under this package)::

    simple / piso / pimple / potential

Every driver implements :class:`IFlowAlgorithm`. ``step`` takes a
:class:`CouplingState` and a :class:`StepTime` and returns an
:class:`AlgorithmResult`. Inside, the drivers share one workflow::

    ITimeArchive.archive              PISO and PIMPLE, once per step
    CouplingIteration.run             once (SIMPLE, PISO) or per outer
        IViscosityStage.apply             (PIMPLE)
        IMomentumPredictor.predict
        ICoupledStage.solve
        IPressureCorrector.correct
        IAfterPressureCorrection          caller hook
        ITurbulenceModel.correct          per TurbulencePolicy

The stage contracts live in :mod:`gridfoam.algorithm.coupling.interfaces`
and their default implementations next to them in
:mod:`gridfoam.algorithm.coupling`. :func:`make_flow_algorithm` builds the
driver named in ``fvSolution``.

OpenFOAM-style utilities (Poisson, ``adjustPhi``, ``constrainHbyA``, …)
live in :mod:`gridfoam.algorithm.support` and are used by both the
coupling stages and ``potential``.

Continuum models live in :mod:`gridfoam.physics` (imported one-way).
"""

from gridfoam.algorithm.coupling.iteration import CouplingIteration
from gridfoam.algorithm.factory import make_flow_algorithm
from gridfoam.algorithm.interfaces import (
    IAfterPressureCorrection,
    IFlowAlgorithm,
)
from gridfoam.algorithm.pimple import Pimple
from gridfoam.algorithm.piso import Piso
from gridfoam.algorithm.potential import PotentialFlowSolver, potential_flow
from gridfoam.algorithm.result import AlgorithmResult, StageResult
from gridfoam.algorithm.simple import Simple
from gridfoam.algorithm.state import CouplingState, StepTime

__all__ = [
    "IFlowAlgorithm",
    "IAfterPressureCorrection",
    "CouplingState",
    "StepTime",
    "CouplingIteration",
    "Simple",
    "Piso",
    "Pimple",
    "PotentialFlowSolver",
    "AlgorithmResult",
    "StageResult",
    "make_flow_algorithm",
    "potential_flow",
]
