"""The scalar transport equation every turbulence model solves.

``ddt(psi) + div(phi, psi) - laplacian(gamma, psi) = sources`` with the
sources supplied by an
:class:`~gridfoam.physics.turbulence.interfaces.ISourceTerms` strategy.
k, epsilon and nuTilda are all instances of
:class:`TurbulenceTransportEquation`; they
differ only in their diffusivity, sources and wall treatment. The models
solve it with :class:`~gridfoam.equation.weighted.WeightedEquation`,
passing the floor of the field and its pinned wall cells.
"""

from __future__ import annotations

from typing import final, override

from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolverContext, TimeLevel
from gridfoam.equation.interfaces import IEquation
from gridfoam.fv.matrix import FvMatrix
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
    boundary : IFieldBoundary
        Boundary update of the field, before assembly and after the
        solve.
    """

    def __init__(
        self,
        name: EquationName,
        context: SolverContext,
        phi: FaceField,
        diffusivity: CellField,
        sources: ISourceTerms,
        *,
        boundary: IFieldBoundary,
    ) -> None:
        self._name = name
        self.context = context
        self.phi = phi
        self.diffusivity = diffusivity
        self.sources = sources
        self.boundary = boundary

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
