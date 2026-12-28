"""Interfaces between equations, discretization policies and numeric kernels.

Fields and matrices cross these boundaries directly. Implementations do not
receive a case context or look up unrelated physical fields.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from torch import Tensor

from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.fv.matrix import FvMatrix
from gridfoam.meta.config.scheme_lines import (
    DdtSelection,
    DivSelection,
    GradSelection,
    LaplacianSelection,
    SnGradSelection,
)

if TYPE_CHECKING:
    from gridfoam.fv.operators.ddt import CrankNicolsonMemory, DdtCorrMemory


class IGradOperator(ABC):
    """Cell-centered gradient with the derivative direction on the last axis."""

    @abstractmethod
    def evaluate(self, field: CellField) -> Tensor:
        """Evaluate a field with corrected boundary values.

        Parameters
        ----------
        field : CellField
            Field evaluated with corrected boundary values.

        Returns
        -------
        Tensor
            Gradient of shape ``(C, *component_shape, 3)`` and physical units
            ``[field] / length``. The tensor carries no dimension metadata.
        """
        ...


class ISnGradOperator(ABC):
    """Surface-normal gradient on single-sided faces and boundary sides."""

    @abstractmethod
    def evaluate(self, field: CellField) -> FaceField:
        """Evaluate a surface-normal gradient from a corrected cell field.

        The result has dimension ``[field] / length`` and stores that
        dimension on the returned face field.

        Parameters
        ----------
        field : CellField
            Corrected cell field.

        Returns
        -------
        FaceField
            Surface-normal gradient with dimension ``[field] / length``.
        """
        ...


class IInterpolationOperator(ABC):
    """Linear cell-to-face interpolation."""

    @abstractmethod
    def evaluate(self, field: CellField) -> FaceField:
        """Interpolate a corrected cell field onto faces.

        The result retains the input dimension.

        Parameters
        ----------
        field : CellField
            Corrected cell field.

        Returns
        -------
        FaceField
            Interpolated face values with the input dimension.
        """
        ...


class IDivOperator(ABC):
    """Implicit and explicit divergence using a selected face scheme."""

    @abstractmethod
    def assemble(self, phi: FaceField, field: CellField) -> FvMatrix:
        """Assemble volume-integrated ``div(phi, field)``.

        ``phi`` is a scalar face flux, positive along the face area vector.
        ``field`` must have evaluated boundary coefficients. Matrix sources
        have units ``[phi] * [field]``.

        Parameters
        ----------
        phi : FaceField
            Scalar face flux, positive along the face area vector.
        field : CellField
            Convected field with evaluated boundary coefficients.

        Returns
        -------
        FvMatrix
            Volume-integrated divergence, with sources of units
            ``[phi] * [field]``.
        """
        ...

    @abstractmethod
    def evaluate(
        self, field: CellField, phi: FaceField | None = None
    ) -> Tensor:
        """Evaluate cell divergence from a boundary-corrected field.

        Without ``phi``, contract the last component axis with face area
        vectors; the result has units ``[field] / length``. With a scalar
        ``phi``, retain all component axes and return values with units
        ``[phi] * [field] / volume``. No dimension metadata is attached.

        Parameters
        ----------
        field : CellField
            Boundary-corrected field.
        phi : FaceField, optional
            Scalar face flux that keeps every component axis.

        Returns
        -------
        Tensor
            Cell divergence without dimension metadata, in units
            ``[field] / length`` or ``[phi] * [field] / volume``.
        """
        ...


class ILaplacianOperator(ABC):
    """Implicit and explicit Laplacian."""

    @abstractmethod
    def assemble(self, gamma: CellField, psi: CellField) -> FvMatrix:
        """Assemble volume-integrated ``laplacian(gamma, psi)``.

        ``psi`` and ``gamma`` require corrected boundaries. Matrix sources
        have units ``[gamma] * [psi] * length``. Callers holding a number
        promote it with
        :func:`~gridfoam.fv.operators.laplacian.uniform_diffusivity`.

        Parameters
        ----------
        gamma : CellField
            Scalar diffusivity with corrected boundaries.
        psi : CellField
            Unknown with corrected boundaries.

        Returns
        -------
        FvMatrix
            Volume-integrated Laplacian, with sources of units
            ``[gamma] * [psi] * length``.
        """
        ...

    @abstractmethod
    def evaluate(self, psi: CellField) -> Tensor:
        """Return cell Laplacians with units ``[psi] / length**2``.

        ``psi`` requires corrected boundary values. The raw tensor retains
        the cell and component axes and carries no dimension metadata.

        Parameters
        ----------
        psi : CellField
            Unknown with corrected boundary values.

        Returns
        -------
        Tensor
            Cell Laplacians with units ``[psi] / length**2`` and no
            dimension metadata.
        """
        ...


class IDdtOperator(ABC):
    """Time derivative and flux correction using archived field values."""

    @abstractmethod
    def assemble(
        self,
        field: CellField,
        dt: float,
        *,
        r_delta_t: Tensor | CellField | None = None,
        memory: CrankNicolsonMemory | None = None,
    ) -> FvMatrix:
        """Assemble the volume-integrated time derivative.

        ``field.old_time`` supplies the required history. ``dt`` is the
        current step width. Local Euler uses cell-wise inverse time steps
        from ``r_delta_t``; Crank-Nicolson reads ``memory``.
        Matrix sources have units ``[field] * volume / time``.

        Parameters
        ----------
        field : CellField
            Cell field whose ``old_time`` supplies the required history.
        dt : float
            Current step width.
        r_delta_t : Tensor or CellField, optional
            Cell-wise inverse time steps used by local Euler.
        memory : CrankNicolsonMemory, optional
            History read by Crank-Nicolson.

        Returns
        -------
        FvMatrix
            Volume-integrated time derivative, with sources of units
            ``[field] * volume / time``.
        """
        ...

    @abstractmethod
    def correct_flux(
        self,
        velocity: CellField,
        phi: FaceField,
        dt: float,
        *,
        r_delta_t: Tensor | CellField | None = None,
        memory: DdtCorrMemory | None = None,
    ) -> FaceField:
        """Return the time correction from archived velocity and face flux.

        ``U`` and ``phi`` must have histories from matching time levels.
        The result has units ``[phi] / time``; it is a correction term to
        scale by the inverse momentum diagonal, not the updated flux.

        Parameters
        ----------
        velocity : CellField
            Velocity with history from the same time levels as ``phi``.
        phi : FaceField
            Face flux with history from the same time levels as ``U``.
        dt : float
            Current step width.
        r_delta_t : Tensor or CellField, optional
            Cell-wise inverse time steps used by local Euler.
        memory : DdtCorrMemory, optional
            ``ddtCorr`` history read by Crank-Nicolson.

        Returns
        -------
        FaceField
            Correction of units ``[phi] / time`` to scale by the inverse
            momentum diagonal, not the updated flux.
        """
        ...


class IOperatorFactory(ABC):
    """Construct numerical kernels from validated scheme selections."""

    @abstractmethod
    def grad(self, selection: GradSelection) -> IGradOperator:
        """Create a cell gradient with the selected base scheme and limiter.

        Parameters
        ----------
        selection : GradSelection
            Validated gradient scheme.

        Returns
        -------
        IGradOperator
            Cell gradient using that base scheme and limiter.
        """
        ...

    @abstractmethod
    def div(self, selection: DivSelection) -> IDivOperator:
        """Create implicit and explicit div with one face scheme.

        Parameters
        ----------
        selection : DivSelection
            Validated face scheme.

        Returns
        -------
        IDivOperator
            Implicit and explicit divergence for that scheme.
        """
        ...

    @abstractmethod
    def laplacian(self, selection: LaplacianSelection) -> ILaplacianOperator:
        """Create a Laplacian with the selected non-orthogonal correction.

        Parameters
        ----------
        selection : LaplacianSelection
            Validated non-orthogonal correction.

        Returns
        -------
        ILaplacianOperator
            Laplacian using that correction.
        """
        ...

    @abstractmethod
    def ddt(self, selection: DdtSelection) -> IDdtOperator:
        """Create a ddt operator and its matching flux correction.

        Parameters
        ----------
        selection : DdtSelection
            Validated time scheme.

        Returns
        -------
        IDdtOperator
            Time derivative and its matching flux correction.
        """
        ...

    @abstractmethod
    def sn_grad(self, selection: SnGradSelection) -> ISnGradOperator:
        """Create a surface-normal gradient.

        The gradient covers single-sided faces and boundary sides.

        Parameters
        ----------
        selection : SnGradSelection
            Validated surface-normal scheme.

        Returns
        -------
        ISnGradOperator
            Gradient on single-sided faces and boundary sides.
        """
        ...

    @abstractmethod
    def interpolation(self) -> IInterpolationOperator:
        """Create linear cell-to-face interpolation."""
        ...


class IImplicitOperators(ABC):
    """Scheme lookup and volume-integrated assembly through ``fvm``."""

    @abstractmethod
    def ddt(
        self,
        field: CellField,
        dt: float | None,
        *,
        r_delta_t: Tensor | CellField | None = None,
        memory: CrankNicolsonMemory | None = None,
    ) -> FvMatrix:
        """Assemble ``ddt(field)`` using its configured time scheme.

        ``dt=None`` selects a zero steady contribution. Transient schemes
        use archived field values and, where needed, local steps or memory.

        Parameters
        ----------
        field : CellField
            Field whose configured time scheme is applied.
        dt : float or None
            Step width, or ``None`` for a zero steady contribution.
        r_delta_t : Tensor or CellField, optional
            Cell-wise inverse time steps where the scheme needs them.
        memory : CrankNicolsonMemory, optional
            Archived state where the scheme needs it.

        Returns
        -------
        FvMatrix
            Volume-integrated ``ddt(field)``.
        """
        ...

    @abstractmethod
    def laplacian(self, gamma: CellField | float, psi: CellField) -> FvMatrix:
        """Assemble ``laplacian(gamma, psi)`` with corrected boundaries.

        Parameters
        ----------
        gamma : CellField or float
            Diffusivity.
        psi : CellField
            Unknown with corrected boundaries.

        Returns
        -------
        FvMatrix
            Volume-integrated Laplacian.
        """
        ...

    @abstractmethod
    def div(self, phi: FaceField, psi: CellField) -> FvMatrix:
        """Assemble convection of ``psi`` by the scalar face flux ``phi``.

        Parameters
        ----------
        phi : FaceField
            Scalar face flux.
        psi : CellField
            Convected cell field.

        Returns
        -------
        FvMatrix
            Volume-integrated convection term.
        """
        ...


class IExplicitOperators(ABC):
    """Scheme lookup and explicit field evaluation through ``fvc``.

    Raw tensor results have physical units but carry no dimension metadata.
    Face-field results include dimension metadata and boundary sides.
    """

    @abstractmethod
    def grad(self, field: CellField) -> Tensor:
        """Return gradients of shape ``(C, *component_shape, 3)``.

        Values have physical units ``[field] / length``.

        Parameters
        ----------
        field : CellField
            Field to differentiate.

        Returns
        -------
        Tensor
            Gradient of shape ``(C, *component_shape, 3)`` with units
            ``[field] / length``.
        """
        ...

    @abstractmethod
    def div(
        self, phi: CellField | FaceField, psi: CellField | None = None
    ) -> Tensor:
        """Return cell divergence, dividing the net face contribution by volume.

        Without ``psi``, ``phi`` must be a cell field; interpolate it and
        contract its last component axis with face area vectors. With
        ``psi``, ``phi`` must be a scalar face flux that convects ``psi``.

        Parameters
        ----------
        phi : CellField or FaceField
            Cell field when ``psi`` is omitted, otherwise a scalar face
            flux.
        psi : CellField, optional
            Cell field convected by the face flux ``phi``.

        Returns
        -------
        Tensor
            Cell divergence, the net face contribution divided by volume.
        """
        ...

    @abstractmethod
    def sn_grad(self, field: CellField) -> FaceField:
        """Return face-normal gradients with dimension ``[field] / length``.

        Parameters
        ----------
        field : CellField
            Cell field differentiated along the face normal.

        Returns
        -------
        FaceField
            Face-normal gradients with dimension ``[field] / length``.
        """
        ...

    @abstractmethod
    def interpolate(self, field: CellField) -> FaceField:
        """Interpolate corrected cell values, retaining their dimension.

        Parameters
        ----------
        field : CellField
            Corrected cell values.

        Returns
        -------
        FaceField
            Face values with the same dimension as ``field``.
        """
        ...


class IDiscretization(ABC):
    """Bind named fields and operators to configured discretization schemes."""

    @property
    @abstractmethod
    def fvm(self) -> IImplicitOperators:
        """Assemble implicit terms of a cell equation as an ``FvMatrix``."""
        ...

    @property
    @abstractmethod
    def fvc(self) -> IExplicitOperators:
        """Evaluate operators on known fields to obtain explicit values."""
        ...

    @property
    @abstractmethod
    def operators(self) -> IOperatorFactory:
        """Factory for the numerical kernels used by both facades."""
        ...

    @abstractmethod
    def ddt_scheme(self, name: str) -> DdtSelection:
        """Select ``ddt(name)`` or the configured default time scheme.

        Parameters
        ----------
        name : str
            Field name inside ``ddt(name)``.

        Returns
        -------
        DdtSelection
            Named time scheme, or the configured default.
        """
        ...

    @abstractmethod
    def grad_scheme(self, key: str) -> GradSelection:
        """Select a gradient by its complete ``grad(...)`` key.

        Parameters
        ----------
        key : str
            Complete ``grad(...)`` key.

        Returns
        -------
        GradSelection
            Gradient scheme selected by ``key``.
        """
        ...

    @abstractmethod
    def div_scheme(self, *names: str) -> DivSelection:
        """Select ``div(*names)`` or the default convection scheme.

        Parameters
        ----------
        *names : str
            Field names inside ``div(*names)``.

        Returns
        -------
        DivSelection
            Named convection scheme, or the default.
        """
        ...

    @abstractmethod
    def laplacian_scheme(self, *names: str) -> LaplacianSelection:
        """Select ``laplacian(*names)`` or the default diffusion scheme.

        Parameters
        ----------
        *names : str
            Field names inside ``laplacian(*names)``.

        Returns
        -------
        LaplacianSelection
            Named diffusion scheme, or the default.
        """
        ...

    @abstractmethod
    def sn_grad_scheme(self, name: str) -> SnGradSelection:
        """Select ``snGrad(name)`` or the default surface-normal gradient.

        Parameters
        ----------
        name : str
            Field name inside ``snGrad(name)``.

        Returns
        -------
        SnGradSelection
            Named surface-normal scheme, or the default.
        """
        ...

    @abstractmethod
    def interpolation_scheme(self, name: str) -> None:
        """Validate the interpolation scheme selected for ``name``.

        Parameters
        ----------
        name : str
            Field name whose interpolation scheme is validated.
        """
        ...
