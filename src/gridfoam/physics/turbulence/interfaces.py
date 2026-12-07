"""Contracts of a turbulence closure and the inputs they read.

``ITurbulenceModel`` supplies the viscosity used by momentum and corrects
its fields after the pressure equation. ``IEddyViscosity`` is the ``nut``
formula of one closure, reading its fields through ``NutInputs``.
``ISourceTerms`` gives the model-specific sources of one transport
equation and ``IFieldBoundary`` the boundary update of its unknown. Each
concrete model implements these contracts itself.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass

from jaxtyping import Float
from phlower_tensor import PhlowerDimensionTensor
from torch import Tensor

from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolvePass, TimeLevel
from gridfoam.fv.matrix import FvMatrix
from gridfoam.meta.field_names import FieldName
from gridfoam.meta.term_names import TermName
from gridfoam.physics.turbulence.delta import cube_root_vol_delta
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.utils.dimensions import assert_compatible

_DEFAULT_PASS = SolvePass()
_STEADY = TimeLevel()


class ITurbulenceModel(ABC):
    """Momentum viscosity and the correction after the pressure equation.

    The discretization, linear solvers and operator weights are fixed for
    a case and belong to the implementation. Methods receive the evolving
    fields and the time level, which carries the Crank-Nicolson histories.
    """

    @abstractmethod
    def momentum_viscosity(
        self,
        state: TurbulenceState,
        velocity: CellField,
        phi: FaceField,
    ) -> TurbulenceState:
        """Return the viscosity state used by the momentum equation.

        A state that already carries ``nu_eff`` is returned unchanged, so a
        later iteration keeps the viscosity written by the previous
        correction. The first call builds it from the closure.

        Parameters
        ----------
        state : TurbulenceState
            Molecular viscosity and any transported fields.
        velocity : CellField
            Velocity used by the closure; inlet/outlet boundaries are
            corrected before evaluating a required gradient.
        phi : FaceField
            Scalar volume flux used to correct inlet/outlet boundaries.

        Returns
        -------
        TurbulenceState
            ``state`` with ``nut`` and ``nu_eff`` filled in.
        """
        ...

    @abstractmethod
    def correct(
        self,
        velocity: CellField,
        phi: FaceField,
        state: TurbulenceState,
        solve_pass: SolvePass = _DEFAULT_PASS,
        time: TimeLevel = _STEADY,
    ) -> TurbulenceState:
        """Correct the turbulence state after the pressure equation.

        Steady flow omits ``dt``. A time step uses ``fvm::ddt`` and requires
        ``store_old_time`` on the transported fields. There is no ``fvOptions``
        contribution. A model that fixes near-wall cells does so before its
        transport equation is solved.

        Parameters
        ----------
        velocity : CellField
            Velocity after the pressure correction.
        phi : FaceField
            Scalar volume flux used to correct inlet/outlet boundaries.
        state : TurbulenceState
            Transported fields and the molecular viscosity.
        solve_pass : SolvePass, optional
            ``Final`` entries and the differentiation of the solves.
        time : TimeLevel, optional
            Step width, local time steps and the histories of the
            transported fields. The default is steady.

        Returns
        -------
        TurbulenceState
            Updated fields, ``nut``, ``nu_eff`` and the linear-solve records.
        """
        ...


@dataclass(frozen=True)
class NutInputs:
    """Fields a ``nut`` formula may read.

    Attributes
    ----------
    nu : CellField
        Molecular kinematic viscosity.
    transported : mapping of FieldName to CellField
        Transported turbulence fields by OpenFOAM name.
    gradient : Tensor or None
        ``fvc::grad(U)`` with shape ``(cells, 3, 3)``.
    wall_distance : Tensor or None
        Distance to the nearest wall.
    delta : Tensor or None
        LES filter width; ``None`` uses ``cubeRootVol``.
    """

    nu: CellField
    transported: Mapping[FieldName, CellField]
    gradient: Float[Tensor, " C 3 3"] | None = None
    wall_distance: Float[Tensor, " C"] | None = None
    delta: Float[Tensor, " C"] | None = None

    def field(
        self, name: FieldName, dimension: PhlowerDimensionTensor
    ) -> CellField:
        """Transported field ``name``, checked against ``dimension``.

        Parameters
        ----------
        name : FieldName
            OpenFOAM name of the field.
        dimension : PhlowerDimensionTensor
            Dimension the field must carry.

        Returns
        -------
        CellField
            The stored field.

        Raises
        ------
        ValueError
            The field is missing.
        DimensionMismatchError
            The field has another dimension.
        """
        value = self.transported.get(name)
        if value is None:
            raise ValueError(f"this turbulence model requires {name}")
        assert_compatible(value.dimension, dimension, name)
        return value

    def require_gradient(self) -> Float[Tensor, " C 3 3"]:
        """Velocity gradient, which the formula cannot do without.

        Returns
        -------
        Tensor
            ``grad(U)`` with shape ``(cells, 3, 3)``.

        Raises
        ------
        ValueError
            No gradient was supplied.
        """
        if self.gradient is None:
            raise ValueError(
                "this turbulence model requires grad(U) (cells, 3, 3)"
            )
        return self.gradient

    def filter_width(self) -> Float[Tensor, " C"]:
        """LES filter width, ``cubeRootVol`` when none was supplied.

        Returns
        -------
        Tensor
            One width per cell on the dtype and device of ``nu``.

        Raises
        ------
        ValueError
            ``delta`` is not one value per cell.
        """
        nu = self.nu
        if self.delta is None:
            return cube_root_vol_delta(nu.grid.cell_volumes)
        if self.delta.shape != (nu.grid.num_cells,):
            raise ValueError("delta must have one value per cell")
        return self.delta.to(dtype=nu.data.dtype, device=nu.data.device)


class IEddyViscosity(ABC):
    """The ``nut`` formula of one closure, with its coefficients bound."""

    @abstractmethod
    def evaluate(self, inputs: NutInputs) -> Float[Tensor, " C"]:
        """``nut`` per cell for an active closure.

        Parameters
        ----------
        inputs : NutInputs
            Fields the formula may read.

        Returns
        -------
        Tensor
            ``nut`` per cell.
        """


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


class IFieldBoundary(ABC):
    """Boundary update of one turbulence transport field."""

    @abstractmethod
    def correct(self, field: CellField) -> CellField:
        """Evaluate the boundary values of ``field``.

        Parameters
        ----------
        field : CellField
            Field whose internal values are current.

        Returns
        -------
        CellField
            ``field`` with its boundary values evaluated.
        """
