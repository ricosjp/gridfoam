"""Settings every equation solve reads.

A discretisation, the linear solvers and the term weights are fixed for a
case. :class:`SolverContext` carries them together, so a stage or driver
takes one argument instead of three. :class:`SolvePass` carries what
changes between passes of one step: whether the ``Final`` entries apply
and how the solve is differentiated. :class:`TimeLevel` carries what
changes between steps: the step width, the local time steps and the
Crank-Nicolson histories. An equation reads them through
:meth:`TimeLevel.ddt`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from torch import Tensor

from gridfoam.core.fields.cell import CellField
from gridfoam.fv.interfaces import IDiscretization, IImplicitOperators
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.ddt import CrankNicolsonMemory, DdtCorrMemory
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


@dataclass(frozen=True, eq=False)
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
        unknown's name. Copied into a read-only mapping.
    ddt_corr : DdtCorrMemory or None
        Crank-Nicolson ``ddtCorr`` history of ``U`` and ``phi``.
    """

    dt: float | None = None
    r_delta_t: Tensor | CellField | None = None
    memories: Mapping[FieldName, CrankNicolsonMemory] = field(
        default_factory=lambda: MappingProxyType({})
    )
    ddt_corr: DdtCorrMemory | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "memories", MappingProxyType(dict(self.memories))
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

    def ddt(self, fvm: IImplicitOperators, field: CellField) -> FvMatrix:
        """``fvm::ddt(field)`` of this step, zero when steady.

        Parameters
        ----------
        fvm : IImplicitOperators
            Implicit operators of the case.
        field : CellField
            Named unknown with its old levels stored.

        Returns
        -------
        FvMatrix
            Transient term with this step's width, local time steps and
            the history of ``field.name``.
        """
        return fvm.ddt(
            field,
            self.dt,
            r_delta_t=self.r_delta_t,
            memory=self.memory(field.name),
        )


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
