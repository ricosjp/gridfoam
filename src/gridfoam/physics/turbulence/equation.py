"""The scalar transport equation every turbulence model solves.

``ddt(psi) + div(phi, psi) - laplacian(gamma, psi) = sources`` with the
sources supplied by an :class:`ISourceTerms` strategy. k, epsilon and
nuTilda are all instances of :class:`TurbulenceTransportEquation`; they
differ only in their diffusivity, sources, floor and wall treatment.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from typing import final, override

from torch import Tensor

from gridfoam.boundary.correct import (
    correct_inlet_outlet,
)
from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolverContext
from gridfoam.equation.interfaces import IEquation
from gridfoam.equation.result import EquationResult
from gridfoam.equation.solve import solve_relaxed, weighted_matrix, weighted_sum
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.linalg.performance import SolverPerformance
from gridfoam.meta.enums import EquationName, SolverGradMode
from gridfoam.meta.field_names import (
    FieldName,
)
from gridfoam.meta.term_names import (
    OperatorWeights,
    TermName,
    convection_diffusion_terms,
    ddt_name,
    div_name,
    laplacian_name,
)
from gridfoam.physics.turbulence._fields import clamp_and_correct
from gridfoam.physics.turbulence._wall import PinnedCells


class ISourceTerms(ABC):
    """Model-specific sources of one turbulence transport equation."""

    @property
    @abstractmethod
    def term_names(self) -> frozenset[TermName]:
        """Names of the matrices :meth:`terms` returns.

        Returns
        -------
        frozenset of TermName
            The source term names, which operator weights may scale.
        """

    @abstractmethod
    def terms(self, field: CellField) -> dict[TermName, FvMatrix]:
        """Source matrices of ``field`` in assembly order.

        Parameters
        ----------
        field : CellField
            The unknown with corrected boundaries.

        Returns
        -------
        dict of TermName to FvMatrix
            Volume-integrated source matrices.
        """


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


def solve_transport(
    field: CellField,
    terms: Mapping[TermName, FvMatrix],
    phi: FaceField,
    solution: ISolverProvider,
    operators: OperatorWeights,
    *,
    equation_name: EquationName,
    final: bool,
    floor: float,
    correct_boundaries: Callable[[CellField], CellField] | None = None,
    fixed: PinnedCells | None = None,
    grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
) -> tuple[CellField, SolverPerformance]:
    """Weight, relax, pin walls, solve and bound one scalar transport field.

    ``equation_name`` selects weights; ``field.name`` selects solver settings.
    Evaluated boundary-cell constraints and explicit wall-function values
    are imposed after relaxation, including rows with a zero diagonal.

    Parameters
    ----------
    field : CellField
        Scalar unknown whose name selects the solver and relaxation.
    terms : mapping of TermName to FvMatrix
        Unweighted term matrices in assembly order.
    phi : FaceField
        Scalar volume flux used when the solved field is bounded.
    solution : ISolverProvider
        Solver and relaxation settings selected by ``field.name``.
    operators : mapping of (equation name, term) to Tensor
        Weights for ``equation_name``, leaving unbound terms at one.
    equation_name : EquationName
        Equation identity that selects the operator weights.
    final : bool
        Whether to use the ``Final`` solver and relaxation entries.
    floor : float
        Lower bound passed to the clamp after the solve.
    correct_boundaries : callable, optional
        Boundary update after the bound, or inlet and outlet correction
        when omitted.
    fixed : tuple of Tensor, optional
        Extra cell indices and values imposed after relaxation.
    grad_mode : SolverGradMode, optional
        ``adjoint`` uses one transposed solve, and ``unrolled``
        records a Krylov iteration.

    Returns
    -------
    field : CellField
        Solved scalar field after the bound and boundary correction.
    performance : SolverPerformance
        Report from the linear solve.
    """
    # The shared equation path: relax, boundary cells, wall cells, solve.
    solved, performance = solve_relaxed(
        weighted_sum(equation_name, terms, operators),
        field,
        solution,
        final=final,
        grad_mode=grad_mode,
        fixed=fixed,
    )
    return clamp_and_correct(
        solved, floor, phi, correct_boundaries
    ), performance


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

    @override
    def matrix(
        self,
        field: CellField,
        *,
        dt: float | None = None,
        r_delta_t: Tensor | CellField | None = None,
        memory: CrankNicolsonMemory | None = None,
    ) -> FvMatrix:
        return weighted_matrix(
            self,
            field,
            self.context.operators,
            dt=dt,
            r_delta_t=r_delta_t,
            memory=memory,
        )

    @override
    def solve(
        self,
        field: CellField,
        solution: ISolverProvider,
        *,
        dt: float | None = None,
        final: bool = False,
        r_delta_t: Tensor | CellField | None = None,
        memory: CrankNicolsonMemory | None = None,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    ) -> EquationResult:
        """Assemble, relax, pin, solve and bound the field.

        Parameters
        ----------
        field : CellField
            Initial unknown; its boundary is refreshed before assembly.
        solution : ISolverProvider
            Solver and relaxation settings selected by ``field.name``.
        dt : float, optional
            Time-step width, or ``None`` to omit the time derivative.
        final : bool, optional
            Select ``Final`` solver and relaxation entries.
        r_delta_t : Tensor or CellField, optional
            Cell-wise inverse time steps for ``localEuler``.
        memory : CrankNicolsonMemory, optional
            Persistent derivative history of this equation.
        grad_mode : SolverGradMode, optional
            ``adjoint`` uses one transposed solve; ``unrolled`` records
            the Krylov iteration.

        Returns
        -------
        EquationResult
            Bounded field with corrected boundary, the linear-solve
            report and the unweighted term matrices.
        """
        field = self.correct(field)
        terms = self.assemble(field, dt=dt, r_delta_t=r_delta_t, memory=memory)
        solved, performance = solve_transport(
            field,
            terms,
            self.phi,
            solution,
            self.context.operators,
            equation_name=self.name,
            final=final,
            floor=self.floor,
            correct_boundaries=self.boundary,
            fixed=self.fixed,
            grad_mode=grad_mode,
        )
        return EquationResult(solved, performance, terms)
