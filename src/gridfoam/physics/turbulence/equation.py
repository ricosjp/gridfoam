"""The scalar transport equation every turbulence model solves.

``ddt(psi) + div(phi, psi) - laplacian(gamma, psi) = sources`` with the
sources supplied by an
:class:`~gridfoam.physics.turbulence.interfaces.ISourceTerms` strategy.
k, epsilon and nuTilda are all instances of
:class:`TurbulenceTransportEquation`; they
differ only in their diffusivity, sources, floor and wall treatment.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import final, override

from torch import Tensor

from gridfoam.boundary.correct import (
    correct_inlet_outlet,
)
from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolvePass, SolverContext
from gridfoam.equation.interfaces import IEquation
from gridfoam.equation.weighted import WeightedEquation
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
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
from gridfoam.physics.turbulence.interfaces import ISourceTerms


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
        Discretisation and term weights.
    phi : FaceField
        Convecting flux, also used by ``inletOutlet`` patches.
    diffusivity : CellField
        Effective diffusivity ``gamma`` with zero-gradient patches.
    sources : ISourceTerms
        Model-specific sources.
    floor : float
        Lower bound applied after the solve.
    boundary : callable, optional
        Boundary update of the field; ``inletOutlet`` correction when
        omitted.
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
        boundary: Callable[[CellField], CellField] | None = None,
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
        if self.boundary is not None:
            return self.boundary(field)
        return correct_inlet_outlet(field, self.phi)

    @override
    def assemble(
        self,
        field: CellField,
        *,
        dt: float | None = None,
        r_delta_t: Tensor | CellField | None = None,
        memory: CrankNicolsonMemory | None = None,
    ) -> dict[TermName, FvMatrix]:
        fvm = self.context.scheme.fvm
        gamma = self.diffusivity
        return {
            ddt_name(field.name): fvm.ddt(
                field, dt, r_delta_t=r_delta_t, memory=memory
            ),
            div_name(field.name): fvm.div(self.phi, field),
            laplacian_name(field.name, gamma.name): -fvm.laplacian(
                gamma, field
            ),
            **self.sources.terms(field),
        }

    def weighted(self) -> WeightedEquation:
        """Solve path of this equation: weights, wall cells and the bound.

        The solved field is clamped at ``floor`` and its boundary updated;
        ``fixed`` cells are imposed after relaxation, including rows with
        a zero diagonal.

        Returns
        -------
        WeightedEquation
            This equation with the case's term weights.
        """
        return WeightedEquation(
            self,
            self.context.operators,
            fixed=self.fixed,
            finish=partial(
                clamp_and_correct,
                floor=self.floor,
                phi=self.phi,
                correct_boundaries=self.boundary,
            ),
        )

    def solve(
        self,
        field: CellField,
        solve_pass: SolvePass,
        *,
        dt: float | None = None,
        r_delta_t: Tensor | CellField | None = None,
    ) -> tuple[CellField, SolveRecord]:
        """Solve with the case's solvers and this equation's history.

        Parameters
        ----------
        field : CellField
            Initial field.
        solve_pass : SolvePass
            ``Final`` entries and the differentiation of the solve.
        dt : float, optional
            Time-step width passed to ``ddt``, or ``None`` to omit it.
        r_delta_t : Tensor or CellField, optional
            Cell-wise inverse time steps for ``localEuler``.

        Returns
        -------
        field : CellField
            Bounded solution with updated boundary values.
        record : SolveRecord
            Linear-solve report under the field's name.
        """
        context = self.context
        solved = self.weighted().solve(
            field,
            context.solution,
            solve_pass,
            dt=dt,
            r_delta_t=r_delta_t,
            memory=context.memory(self.name),
        )
        return solved.field, SolveRecord(solved.field.name, solved.performance)
