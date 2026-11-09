"""Scalar transport assembled from a case equation configuration."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from torch import Tensor

from gridfoam.boundary.conditions.flow import InletOutletBC
from gridfoam.boundary.correct import (
    correct_boundary,
    evaluate_local_boundaries,
)
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.equation.helper import solve_equation, weighted_matrix
from gridfoam.equation.interfaces import IEquation
from gridfoam.equation.result import EquationResult
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.config.user_defined_eq import ScalarTransportConfig
from gridfoam.meta.enums import EquationName, SolverGradMode
from gridfoam.meta.field_names import field_name
from gridfoam.meta.term_names import (
    TermName,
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
        *,
        operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
    ) -> None:
        if config.flux is None and flux is not None:
            raise ValueError(f"{config.name}: flux was not configured")
        if config.flux is not None and flux is None:
            raise ValueError(f"{config.name}: missing flux {config.flux}")
        self.scheme = scheme
        self.config = config
        self.flux = flux
        self.diffusivity = diffusivity
        self.operators = {} if operators is None else operators

    @property
    def name(self) -> EquationName:
        """Configuration name used to select operator weights.

        Built-in equations use :class:`EquationName`. A user equation is
        identified by its configuration name, which is not one of those
        members. The string is the weight-table key.
        """
        return cast(EquationName, self.config.name)

    def correct(self, field: CellField) -> CellField:
        """Evaluate local boundaries, using the flux for inletOutlet.

        Parameters
        ----------
        field : CellField
            Unknown whose local boundary conditions are evaluated.

        Returns
        -------
        CellField
            Field with local boundaries evaluated, including inletOutlet.

        Raises
        ------
        ValueError
            An inletOutlet patch is set and this equation has no flux.
        """
        evaluations = evaluate_local_boundaries(field)
        boundary = field.boundary
        if boundary is None or field.calculated:
            return correct_boundary(field, evaluations)
        flux = self.flux
        for patch_name, condition in boundary.patches.items():
            if not isinstance(condition, InletOutletBC):
                continue
            if flux is None:
                raise ValueError(
                    f"{field.name}: inletOutlet requires a convecting flux"
                )
            for patch in field.grid.patches[patch_name]:
                if not patch.num_faces:
                    continue
                evaluations[patch_name, patch.kind, patch.side] = (
                    condition.evaluate(field, patch, phi=flux)
                )
        return correct_boundary(field, evaluations)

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

    def matrix(
        self,
        field: CellField,
        *,
        dt: float | None = None,
        r_delta_t: Tensor | CellField | None = None,
        memory: CrankNicolsonMemory | None = None,
    ) -> FvMatrix:
        """Assemble a boundary-corrected field and apply term weights.

        Parameters
        ----------
        field : CellField
            Unknown corrected before the weighted assembly.
        dt : float, optional
            Time-step width forwarded to assembly.
        r_delta_t : Tensor or CellField, optional
            Cell-wise inverse time steps forwarded to assembly.
        memory : CrankNicolsonMemory, optional
            Derivative history forwarded to assembly.

        Returns
        -------
        FvMatrix
            Boundary-corrected, weighted sum of the term matrices.
        """
        return weighted_matrix(
            self,
            field,
            self.operators,
            dt=dt,
            r_delta_t=r_delta_t,
            memory=memory,
        )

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
        """Assemble, weight, relax and solve this scalar equation.

        Parameters
        ----------
        field : CellField
            Initial unknown, corrected before assembly and after the solve.
        solution : ISolverProvider
            Solver and relaxation settings selected by ``field.name``.
        dt : float, optional
            Current time-step width, or ``None`` to omit the time
            derivative.
        final : bool, optional
            Select ``Final`` solver and relaxation entries.
        r_delta_t : Tensor or CellField, optional
            Cell-wise inverse time steps for ``localEuler``.
        memory : CrankNicolsonMemory, optional
            Persistent derivative history for this equation.
        grad_mode : SolverGradMode, optional
            ``adjoint`` uses one transposed solve; ``unrolled`` records
            the Krylov iteration.

        Returns
        -------
        EquationResult
            Solved field, linear-solve report and unweighted term matrices.
        """
        return solve_equation(
            self,
            field,
            solution,
            self.operators,
            dt=dt,
            final=final,
            r_delta_t=r_delta_t,
            memory=memory,
            grad_mode=grad_mode,
        )
