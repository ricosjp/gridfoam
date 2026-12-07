"""The scalar transport equation every turbulence model solves.

``ddt(psi) + div(phi, psi) - laplacian(gamma, psi) = sources`` with the
sources supplied by an
:class:`~gridfoam.physics.turbulence.interfaces.ISourceTerms` strategy.
k, epsilon and nuTilda are all instances of
:class:`TurbulenceTransportEquation`; they
differ only in their diffusivity, sources, floor and wall treatment.
"""

from __future__ import annotations

from typing import final, override

from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolvePass, SolverContext, TimeLevel
from gridfoam.equation.interfaces import IEquation
from gridfoam.equation.solve import solve_relaxed, weighted_sum
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.performance import SolveRecord
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import (
    FieldName,
)
from gridfoam.meta.term_names import (
    TermName,
    convection_diffusion_terms,
    ddt_name,
    div_name,
    laplacian_name,
)
from gridfoam.physics.turbulence._fields import clamp_and_correct
from gridfoam.physics.turbulence._wall import PinnedCells
from gridfoam.physics.turbulence.interfaces import (
    IFieldBoundary,
    ISourceTerms,
)

_STEADY = TimeLevel()


def transport_term_names(
    field: FieldName,
    diffusivity: FieldName,
    sources: frozenset[TermName],
) -> frozenset[TermName]:
    """Every term name of a turbulence transport equation.

    Parameters
    ----------
    field : FieldName
        The transported field.
    diffusivity : FieldName
        Name of the effective diffusivity field.
    sources : frozenset of TermName
        Names of the model-specific sources.

    Returns
    -------
    frozenset of TermName
        ``ddt``, ``div``, ``laplacian`` and the source names.
    """
    return convection_diffusion_terms(field, diffusivity) | sources


@final
class TurbulenceTransportEquation(IEquation):
    """``ddt + div(phi) - laplacian(gamma) = sources`` for one field.

    Parameters
    ----------
    name : EquationName
        Equation identity; selects the operator weights.
    context : SolverContext
        Discretization and term weights.
    phi : FaceField
        Convecting flux, also used by ``inletOutlet`` patches.
    diffusivity : CellField
        Effective diffusivity ``gamma`` with zero-gradient patches.
    sources : ISourceTerms
        Model-specific sources.
    floor : float
        Lower bound applied after the solve.
    boundary : IFieldBoundary
        Boundary update of the field, before assembly and after the
        bound.
    fixed : PinnedCells, optional
        Cells imposed after relaxation, such as epsilon wall cells.
    """

    def __init__(
        self,
        name: EquationName,
        context: SolverContext,
        phi: FaceField,
        diffusivity: CellField,
        sources: ISourceTerms,
        *,
        floor: float,
        boundary: IFieldBoundary,
        fixed: PinnedCells | None = None,
    ) -> None:
        self._name = name
        self.context = context
        self.phi = phi
        self.diffusivity = diffusivity
        self.sources = sources
        self.floor = floor
        self.boundary = boundary
        self.fixed = fixed

    @property
    @override
    def name(self) -> EquationName:
        return self._name

    def term_names(self, field: FieldName) -> frozenset[TermName]:
        """Every term name :meth:`assemble` returns for ``field``.

        Parameters
        ----------
        field : FieldName
            The transported field.

        Returns
        -------
        frozenset of TermName
            ``ddt``, ``div``, ``laplacian`` and the source names.
        """
        return transport_term_names(
            field, self.diffusivity.name, self.sources.term_names
        )

    @override
    def correct(self, field: CellField) -> CellField:
        return self.boundary.correct(field)

    @override
    def assemble(
        self, field: CellField, time: TimeLevel = _STEADY
    ) -> dict[TermName, FvMatrix]:
        fvm = self.context.scheme.fvm
        gamma = self.diffusivity
        return {
            ddt_name(field.name): time.ddt(fvm, field),
            div_name(field.name): fvm.div(self.phi, field),
            laplacian_name(field.name, gamma.name): -fvm.laplacian(
                gamma, field
            ),
            **self.sources.terms(field),
        }

    def bound(self, field: CellField) -> CellField:
        """Clamp the solved field at ``floor`` and correct its boundary.

        Parameters
        ----------
        field : CellField
            Field just solved.

        Returns
        -------
        CellField
            Bounded field with its boundary corrected.
        """
        return clamp_and_correct(field, self.floor, self.boundary)

    def solve(
        self,
        field: CellField,
        solve_pass: SolvePass,
        time: TimeLevel,
    ) -> tuple[CellField, SolveRecord]:
        """Correct, weight, relax and solve, then bound the solution.

        ``fixed`` cells are imposed after relaxation, including rows with
        a zero diagonal; the solution is clamped at ``floor`` and its
        boundary updated by :meth:`bound`.

        Parameters
        ----------
        field : CellField
            Initial field.
        solve_pass : SolvePass
            ``Final`` entries and the differentiation of the solve.
        time : TimeLevel
            Step width, local time steps and the history of
            ``field.name``.

        Returns
        -------
        field : CellField
            Bounded solution with updated boundary values.
        record : SolveRecord
            Linear-solve report under the field's name.
        """
        field = self.correct(field)
        matrix = weighted_sum(
            self.name, self.assemble(field, time), self.context.operators
        )
        solved, performance = solve_relaxed(
            matrix, field, self.context.solution, solve_pass, fixed=self.fixed
        )
        bounded = self.bound(solved)
        return bounded, SolveRecord(bounded.name, performance)
