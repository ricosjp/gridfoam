"""Field-name resolution for interchangeable linear solver objects."""

from collections.abc import Callable
from typing import final, override

from gridfoam.linalg.interfaces import ILinearSolver, ISolverProvider
from gridfoam.linalg.solve import make_solver
from gridfoam.meta.config.fvsolution import (
    FvSolutionConfig,
    RelaxationFactorsConfig,
    SolverConfig,
)


@final
class SolverProvider(ISolverProvider):
    """fvSolution lookup with an injectable solver factory.

    A factory can provide a user solver for any selected configuration.
    Equations only depend on ISolverProvider and ILinearSolver.
    """

    def __init__(
        self,
        config: FvSolutionConfig,
        *,
        factory: Callable[[SolverConfig], ILinearSolver] = make_solver,
    ) -> None:
        self.config = config
        self.factory = factory

    @property
    @override
    def relaxation_factors(self) -> RelaxationFactorsConfig:
        return self.config.relaxation_factors

    @property
    @override
    def adjust_phi(self) -> bool:
        return self.config.adjust_phi

    @override
    def solver(self, name: str, *, final: bool = False) -> ILinearSolver:
        return self.factory(self.config.solver(name, final=final))
