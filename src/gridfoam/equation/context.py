"""Settings every equation solve reads.

A discretisation, the linear solvers, the term weights and the
Crank-Nicolson histories are fixed for a case. :class:`SolverContext`
carries them together, so a stage or driver takes one argument instead of
four. :class:`SolvePass` carries what changes between passes of one step:
whether the ``Final`` entries apply and how the solve is differentiated.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.enums import SolverGradMode
from gridfoam.meta.term_names import EquationKey, OperatorWeights


@dataclass(frozen=True)
class SolvePass:
    """How the equations of one pass are solved.

    Attributes
    ----------
    final : bool
        Select the ``Final`` solver and relaxation entries, as on the
        last outer corrector of PIMPLE.
    grad_mode : SolverGradMode
        ``adjoint`` differentiates each linear solve with one transposed
        solve; ``unrolled`` records the Krylov iteration.
    """

    final: bool = False
    grad_mode: SolverGradMode = SolverGradMode.ADJOINT

    def as_final(self, final: bool = True) -> SolvePass:
        """Copy with ``final`` replaced.

        Parameters
        ----------
        final : bool, optional
            The new ``final`` flag.

        Returns
        -------
        SolvePass
            The same ``grad_mode`` with ``final``.
        """
        return replace(self, final=final)


@dataclass(frozen=True)
class SolverContext:
    """Discretisation, solvers, term weights and time histories of a case.

    Attributes
    ----------
    scheme : IDiscretization
        ``fvSchemes`` lookup.
    solution : ISolverProvider
        Linear solvers and relaxation factors, selected by field name.
    operators : OperatorWeights
        Term weights; unlisted terms keep weight one.
    memories : mapping of EquationKey to CrankNicolsonMemory
        Crank-Nicolson histories, kept by the caller across steps.
    """

    scheme: IDiscretization
    solution: ISolverProvider
    operators: OperatorWeights = field(
        default_factory=lambda: MappingProxyType({})
    )
    memories: Mapping[EquationKey, CrankNicolsonMemory] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def memory(self, equation: EquationKey) -> CrankNicolsonMemory | None:
        """Crank-Nicolson history of ``equation``, if the case keeps one.

        Parameters
        ----------
        equation : EquationKey
            Equation whose history is requested.

        Returns
        -------
        CrankNicolsonMemory or None
            The stored history.
        """
        return self.memories.get(equation)

    def without_history(self) -> SolverContext:
        """Copy without Crank-Nicolson histories, for steady iterations.

        Returns
        -------
        SolverContext
            The same settings with empty ``memories``.
        """
        return replace(self, memories=MappingProxyType({}))
