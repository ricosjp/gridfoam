"""Settings every equation solve reads.

A discretisation, the linear solvers and the term weights are fixed for a
case. :class:`SolverContext` carries them together, so a stage or driver
takes one argument instead of three. :class:`SolvePass` carries what
changes between passes of one step: whether the ``Final`` entries apply
and how the solve is differentiated. :class:`TimeLevel` carries what
changes between steps: the step width, the local time steps and the
Crank-Nicolson histories.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from torch import Tensor

from gridfoam.core.fields.cell import CellField
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.enums import SolverGradMode
from gridfoam.meta.field_names import FieldName
from gridfoam.meta.term_names import OperatorWeights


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
class TimeLevel:
    """Time-derivative inputs of every equation in one step.

    Attributes
    ----------
    dt : float or None
        Step width, or ``None`` for a steady solve without ``ddt``.
    r_delta_t : Tensor or CellField, optional
        Cell-wise inverse time steps for ``localEuler``.
    memories : mapping of FieldName to CrankNicolsonMemory
        Crank-Nicolson histories advanced for this step, keyed by the
        unknown's name.
    """

    dt: float | None = None
    r_delta_t: Tensor | CellField | None = None
    memories: Mapping[FieldName, CrankNicolsonMemory] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def memory(self, name: FieldName) -> CrankNicolsonMemory | None:
        """Crank-Nicolson history of the unknown ``name``, if kept.

        Parameters
        ----------
        name : FieldName
            Unknown whose history is requested.

        Returns
        -------
        CrankNicolsonMemory or None
            The history advanced for this step.
        """
        return self.memories.get(name)


@dataclass(frozen=True)
class SolverContext:
    """Discretisation, solvers and term weights of a case.

    Attributes
    ----------
    scheme : IDiscretization
        ``fvSchemes`` lookup.
    solution : ISolverProvider
        Linear solvers and relaxation factors, selected by field name.
    operators : OperatorWeights
        Term weights; unlisted terms keep weight one.
    """

    scheme: IDiscretization
    solution: ISolverProvider
    operators: OperatorWeights = field(
        default_factory=lambda: MappingProxyType({})
    )
