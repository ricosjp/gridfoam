"""Scalar transport assembled from a case equation configuration."""

from __future__ import annotations

from torch import Tensor

from gridfoam.boundary.conditions.interfaces import BoundaryInputs
from gridfoam.boundary.correct import (
    correct_coupled_boundary,
)
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.equation.interfaces import IEquation
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.meta.config.user_defined_eq import ScalarTransportConfig
from gridfoam.meta.field_names import field_name
from gridfoam.meta.term_names import (
    TermName,
    UserEquationName,
    ddt_name,
    div_name,
    laplacian_name,
    source_name,
)


class ScalarTransportEquation(IEquation):
    """``ddt(psi) + div(flux, psi) - laplacian(gamma, psi) = Su``.

    ``name`` is the configuration name and selects operator weights.
    The linear solver and relaxation are selected by ``field.name``.
    A steady equation, or a solve with ``dt=None``, omits ``ddt``.
    ``flux=None`` omits convection.
    """

    def __init__(
        self,
        scheme: IDiscretization,
        config: ScalarTransportConfig,
        flux: FaceField | None,
        diffusivity: CellField | float,
    ) -> None:
        if config.flux is None and flux is not None:
            raise ValueError(f"{config.name}: flux was not configured")
        if config.flux is not None and flux is None:
            raise ValueError(f"{config.name}: missing flux {config.flux}")
        self.scheme = scheme
        self.config = config
        self.flux = flux
        self.diffusivity = diffusivity

    @property
    def name(self) -> UserEquationName:
        """Configuration name used to select operator weights."""
        return UserEquationName(self.config.name)

    def correct(self, field: CellField) -> CellField:
        """Evaluate the boundaries, supplying the convecting flux.

        Parameters
        ----------
        field : CellField
            Unknown whose boundary conditions are evaluated.

        Returns
        -------
        CellField
            Field with every boundary evaluated, including inletOutlet.

        Raises
        ------
        ValueError
            A condition such as inletOutlet needs a flux this equation
            does not have, or another input no scalar equation supplies.
        """
        return correct_coupled_boundary(field, BoundaryInputs(phi=self.flux))

    def assemble(
        self,
        field: CellField,
        *,
        dt: float | None = None,
        r_delta_t: Tensor | CellField | None = None,
        memory: CrankNicolsonMemory | None = None,
    ) -> dict[TermName, FvMatrix]:
        """Assemble unweighted ``ddt``, ``div``, ``laplacian`` and source.

        Parameters
        ----------
        field : CellField
            Scalar unknown named by this equation's configuration.
        dt : float, optional
            Time-step width, ignored when the equation is steady or this
            is ``None``.
        r_delta_t : Tensor or CellField, optional
            Cell-wise inverse time steps for ``localEuler``.
        memory : CrankNicolsonMemory, optional
            Persistent derivative history for ``ddt``.

        Returns
        -------
        dict of TermName to FvMatrix
            Unweighted ``ddt``, ``div``, ``laplacian`` and source matrices.

        Raises
        ------
        ValueError
            ``field`` is not named for this equation or is not scalar.
        """
        label = field_name(self.config.field)
        if field.name != label:
            raise ValueError(
                f"{self.config.name} solves {label}, got {field.name}"
            )
        if field.component_shape != ():
            raise ValueError(f"{label}: scalar transport requires a scalar")
        terms: dict[TermName, FvMatrix] = {}
        fvm = self.scheme.fvm
        if self.config.is_transient and dt is not None:
            terms[ddt_name(label)] = fvm.ddt(
                field, dt, r_delta_t=r_delta_t, memory=memory
            )
        flux = self.flux
        if flux is not None and self.config.flux is not None:
            terms[div_name(label, field_name(self.config.flux))] = fvm.div(
                flux, field
            )
        gamma = self.diffusivity
        if isinstance(gamma, CellField):
            key = laplacian_name(label, gamma.name)
        else:
            key = laplacian_name(label)
        terms[key] = -fvm.laplacian(gamma, field)
        source = FvMatrix.zeros(field.grid, ())
        if self.config.source != 0.0:
            source = source.add_source(
                field.grid.cell_volumes * self.config.source
            )
        terms[source_name(label)] = source
        return terms
