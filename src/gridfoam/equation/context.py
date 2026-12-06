"""Settings every equation solve reads.

A discretisation, the linear solvers and the term weights are fixed for a
case. :class:`SolverContext` carries them together, so a stage or driver
takes one argument instead of three. :class:`SolvePass` carries what
changes between passes of one step: whether the ``Final`` entries apply
and how the solve is differentiated. :class:`TimeLevel` carries what
changes between steps: the step width, the local time steps and the
Crank-Nicolson :class:`TimeHistory`. An equation reads them through
:meth:`TimeLevel.ddt`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from torch import Tensor

from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.fv.interfaces import IDiscretization, IImplicitOperators
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.ddt import CrankNicolsonMemory, DdtCorrMemory
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.config.scheme_lines import DdtSelection
from gridfoam.meta.enums import DdtScheme, SolverGradMode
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
class TimeHistory:
    """Crank-Nicolson histories carried from one step to the next.

    A history is a value. Whoever stores an unknown's old level advances
    its history once with :meth:`advance` (or :meth:`advance_ddt_corr`)
    and keeps the returned copy; every solve of the step only reads it.

    ========================  =========================  =================
    Unknown                   Old level stored by        History advanced
    ========================  =========================  =================
    ``U`` and ``ddtCorr``     ``OldTimeArchive``         ``OldTimeArchive``
    ``k``, ``epsilon``, ...   ``OldTimeArchive``         ``OldTimeArchive``
    ``T``                     ``BoussinesqEnergy``       ``OldTimeArchive``
    user scalars              ``UserEquations``          ``UserEquations``
    ========================  =========================  =================

    ``OldTimeArchive`` advances the history of each unknown whose old
    level changed during its ``archive`` call, so ``T`` is advanced
    after the energy stage stores it and user scalars, stored before the
    flow step, are left to the runner's ``UserEquations.archive``.

    The value lives on ``Simulation.history`` between steps (created by
    ``Simulation.create`` from ``IPhysicsModule.memory_fields`` and reset
    by remesh) and on ``CouplingState.history`` inside a flow step.
    :meth:`TimeLevel.ddt` reads the ``ddt`` histories; the pressure
    corrector reads ``ddt_corr``.

    Attributes
    ----------
    memories : mapping of FieldName to CrankNicolsonMemory
        ``ddt`` histories keyed by the unknown's name. Copied into a
        read-only mapping.
    ddt_corr : DdtCorrMemory or None
        ``ddtCorr`` history of ``U`` and ``phi``, created on the first
        step that needs it.
    """

    memories: Mapping[FieldName, CrankNicolsonMemory] = field(
        default_factory=lambda: MappingProxyType({})
    )
    ddt_corr: DdtCorrMemory | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "memories", MappingProxyType(dict(self.memories))
        )

    @classmethod
    def fresh(cls, names: Iterable[FieldName]) -> TimeHistory:
        """Empty histories of the unknowns ``names``.

        Parameters
        ----------
        names : iterable of FieldName
            Unknowns that keep a Crank-Nicolson history.

        Returns
        -------
        TimeHistory
            One unadvanced :class:`CrankNicolsonMemory` per name and no
            ``ddtCorr`` history.
        """
        return cls({name: CrankNicolsonMemory() for name in names})

    def with_memories(
        self, updates: Mapping[FieldName, CrankNicolsonMemory]
    ) -> TimeHistory:
        """Copy with ``updates`` replacing the named ``ddt`` histories.

        Parameters
        ----------
        updates : mapping of FieldName to CrankNicolsonMemory
            Advanced histories; the others are kept.

        Returns
        -------
        TimeHistory
            The updated histories.
        """
        return replace(self, memories={**self.memories, **updates})

    def advance(self, field: CellField, selection: DdtSelection) -> TimeHistory:
        """Advance the history of ``field`` after its old level was stored.

        Parameters
        ----------
        field : CellField
            Unknown right after ``store_old_time``; its name selects the
            history.
        selection : DdtSelection
            ``ddt`` scheme of ``field``.

        Returns
        -------
        TimeHistory
            A copy with the advanced history, or this value when the
            scheme is not Crank-Nicolson.

        Raises
        ------
        ValueError
            The history was already advanced for ``field.old_time``.
        """
        if selection.scheme is not DdtScheme.CRANK_NICOLSON:
            return self
        memory = self.memories[field.name].advance(field, selection.oc_coeff)
        return self.with_memories({field.name: memory})

    def advance_ddt_corr(
        self, velocity: CellField, phi: FaceField, selection: DdtSelection
    ) -> TimeHistory:
        """Advance the ``ddtCorr`` history after ``U`` and ``phi`` were stored.

        Parameters
        ----------
        velocity : CellField
            Velocity right after ``store_old_time``.
        phi : FaceField
            Flux right after ``store_old_time``.
        selection : DdtSelection
            ``ddt`` scheme of the velocity.

        Returns
        -------
        TimeHistory
            A copy with the advanced ``ddt_corr``, created on first use,
            or this value when the scheme is not Crank-Nicolson.
        """
        if selection.scheme is not DdtScheme.CRANK_NICOLSON:
            return self
        memory = self.ddt_corr or DdtCorrMemory()
        return replace(
            self, ddt_corr=memory.advance(velocity, phi, selection.oc_coeff)
        )


@dataclass(frozen=True, eq=False)
class TimeLevel:
    """Time-derivative inputs of every equation in one step.

    Attributes
    ----------
    dt : float or None
        Step width, or ``None`` for a steady solve without ``ddt``.
    r_delta_t : Tensor or CellField, optional
        Cell-wise inverse time steps for ``localEuler``.
    history : TimeHistory
        Crank-Nicolson histories advanced for this step.
    """

    dt: float | None = None
    r_delta_t: Tensor | CellField | None = None
    history: TimeHistory = field(default_factory=TimeHistory)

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
            memory=self.history.memories.get(field.name),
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
