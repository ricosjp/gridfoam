"""Shared plumbing of every turbulence closure.

A closure subclasses :class:`TurbulenceTransport` and supplies three
things in its own module: the setup metadata ``info``, the ``nut``
formula ``eddy_viscosity`` and, for a transported model, ``correct``.
The base class owns the case settings, the viscosity handed to momentum,
the ``nut`` refresh with its wall functions and the ``fvm::ddt`` lookup.
:mod:`gridfoam.physics.turbulence.transport.registry` maps each
configuration class to its closure.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields import CellField, FaceField
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.config.property import TurbulenceConfig
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import NU_EFF, NU_MOLECULAR, FieldName, K
from gridfoam.meta.term_names import TermName
from gridfoam.physics.turbulence.closure import (
    NutInputs,
    eddy_viscosity_field,
    molecular_viscosity,
)
from gridfoam.physics.turbulence.models import (
    TurbulenceModelInfo,
    turbulence_enabled,
)
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.physics.turbulence.transport._assembly import (
    correct_nut_boundary,
    extrapolated,
    velocity_gradient,
)
from gridfoam.physics.turbulence.transport.interfaces import ITurbulenceModel
from gridfoam.utils.dimensions import assert_compatible, dimViscosity

if TYPE_CHECKING:
    from gridfoam.algorithm.result import SolveRecord


class TurbulenceTransport[C: TurbulenceConfig](ITurbulenceModel):
    """Case settings, ``nut`` refresh and momentum viscosity of a closure.

    Parameters
    ----------
    config : C
        Closure settings from the case; subclasses narrow its type.
    scheme : IDiscretization
        ``fvSchemes`` for the closure gradient and transport equations.
    solution : ISolverProvider
        Solvers and equation relaxation, looked up by field name.
    operators : mapping, optional
        Weights keyed by ``(equation name, term name)``. Unlisted terms
        keep weight one.
    memories : mapping, optional
        Persistent Crank-Nicolson histories keyed by equation name.

    Attributes
    ----------
    info : TurbulenceModelInfo
        Class-level setup metadata of the closure.
    """

    info: ClassVar[TurbulenceModelInfo]

    def __init__(
        self,
        config: C,
        scheme: IDiscretization,
        solution: ISolverProvider,
        *,
        operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
        memories: Mapping[EquationName, CrankNicolsonMemory] | None = None,
    ) -> None:
        self.config: C = config
        self.scheme = scheme
        self.solution = solution
        self.operators = {} if operators is None else operators
        self.memories = memories

    # -- nut formula ---------------------------------------------------------
    @classmethod
    @abstractmethod
    def eddy_viscosity(
        cls, config: TurbulenceConfig, inputs: NutInputs
    ) -> Float[Tensor, " C"]:
        """Cell values of ``nut`` for an active closure.

        Parameters
        ----------
        config : TurbulenceConfig
            Closure coefficients.
        inputs : NutInputs
            Fields the formula may read.

        Returns
        -------
        Tensor
            ``nut`` per cell.
        """

    @classmethod
    def turbulent_viscosity(
        cls, config: TurbulenceConfig, inputs: NutInputs
    ) -> CellField:
        """``nut`` field, zero when ``turbulence`` is switched off.

        Parameters
        ----------
        config : TurbulenceConfig
            Closure coefficients and the ``turbulence`` switch.
        inputs : NutInputs
            Fields the formula may read.

        Returns
        -------
        CellField
            ``nut`` with dimension ``dimViscosity`` and no boundary.
        """
        nu = inputs.nu
        assert_compatible(nu.dimension, dimViscosity, "nu")
        if not turbulence_enabled(config):
            values = nu.data.new_zeros(nu.grid.num_cells)
        else:
            values = cls.eddy_viscosity(config, inputs)
        return eddy_viscosity_field(nu, values)

    # -- ITurbulenceModel ----------------------------------------------------
    def momentum_viscosity(
        self,
        state: TurbulenceState,
        velocity: CellField,
        phi: FaceField,
    ) -> TurbulenceState:
        if state.nu_eff is not None:
            return state
        return self.rebuild(
            state,
            velocity,
            phi,
            gradient=self.closure_gradient(velocity, phi),
            performances=state.performances,
        )

    # -- helpers for subclasses ----------------------------------------------
    def closure_gradient(
        self, velocity: CellField, phi: FaceField
    ) -> Float[Tensor, " C 3 3"] | None:
        """``grad(U)`` when ``info.needs_gradient`` is set, else ``None``.

        Parameters
        ----------
        velocity : CellField
            Velocity corrected on inlet/outlet patches before the
            gradient.
        phi : FaceField
            Scalar volume flux used by that correction.

        Returns
        -------
        Tensor or None
            ``grad(U)`` of shape ``(cells, 3, 3)``.
        """
        if self.info.needs_gradient:
            return velocity_gradient(velocity, phi, self.scheme)
        return None

    def nut_inputs(
        self,
        state: TurbulenceState,
        gradient: Float[Tensor, " C 3 3"] | None,
    ) -> NutInputs:
        """Inputs of :meth:`eddy_viscosity` taken from ``state``.

        Parameters
        ----------
        state : TurbulenceState
            Molecular viscosity, transported fields and wall distance.
        gradient : Tensor or None
            ``grad(U)`` of shape ``(cells, 3, 3)``.

        Returns
        -------
        NutInputs
            Inputs with the default ``cubeRootVol`` filter width.
        """
        return NutInputs(
            state.nu,
            state.transported,
            gradient=gradient,
            wall_distance=state.wall_distance,
        )

    def rebuild(
        self,
        state: TurbulenceState,
        velocity: CellField,
        phi: FaceField,
        *,
        transported: Mapping[FieldName, CellField] | None = None,
        gradient: Float[Tensor, " C 3 3"] | None = None,
        performances: tuple[SolveRecord, ...] = (),
    ) -> TurbulenceState:
        """Store ``transported``, then rebuild ``nut`` and ``nuEff``.

        Parameters
        ----------
        state : TurbulenceState
            Previous state supplying ``nu``, the wall distance and the
            patch conditions of the stored ``nut``.
        velocity : CellField
            Velocity read by the ``nut`` wall functions and the
            generalized-Newtonian viscosity.
        phi : FaceField
            Scalar volume flux used by inlet and outlet patches.
        transported : mapping of FieldName to CellField, optional
            Updated transported fields; others keep their stored value.
        gradient : Tensor, optional
            Velocity gradient of shape ``(cells, 3, 3)`` for the closure.
        performances : tuple of SolveRecord, optional
            Linear-solve records stored on the returned state.

        Returns
        -------
        TurbulenceState
            State carrying the fields, rebuilt ``nut`` and ``nuEff``.
        """
        if transported:
            state = state.with_transported(transported)
        nut = correct_nut_boundary(
            self.turbulent_viscosity(
                self.config, self.nut_inputs(state, gradient)
            ),
            state.nut,
            velocity=velocity,
            phi=phi,
            nu=state.nu,
            k=state.get(K),
        )
        molecular = molecular_viscosity(
            self.config, state.nu, velocity, gradient
        )
        molecular = extrapolated(molecular, molecular.data, NU_MOLECULAR)
        nu_eff = (molecular + nut).with_name(NU_EFF)
        return replace(state, nut=nut, nu_eff=nu_eff, performances=performances)

    def lagged_nut(
        self,
        state: TurbulenceState,
        velocity: CellField,
        phi: FaceField,
        gradient: Float[Tensor, " C 3 3"] | None,
    ) -> CellField:
        """Stored ``nut`` with corrected patches, else the closure value.

        Parameters
        ----------
        state : TurbulenceState
            Fields of the current corrector; ``state.nut`` is the value
            lagged from the previous one.
        velocity : CellField
            Velocity read by the ``nut`` wall functions.
        phi : FaceField
            Scalar volume flux used by inlet and outlet patches.
        gradient : Tensor or None
            Velocity gradient for a closure that reads it.

        Returns
        -------
        CellField
            Boundary-corrected ``nut``.
        """
        nut = state.nut
        if nut is None:
            nut = self.turbulent_viscosity(
                self.config, self.nut_inputs(state, gradient)
            )
        return correct_nut_boundary(
            nut,
            state.nut,
            velocity=velocity,
            phi=phi,
            nu=state.nu,
            k=state.get(K),
        )

    def ddt(
        self,
        field: CellField,
        equation: EquationName,
        dt: float | None,
        r_delta_t: Tensor | CellField | None,
    ) -> FvMatrix:
        """``fvm::ddt`` with the Crank-Nicolson history of ``equation``.

        Parameters
        ----------
        field : CellField
            Transported unknown.
        equation : EquationName
            Selects the Crank-Nicolson history.
        dt : float or None
            Time step, or ``None`` for a steady equation.
        r_delta_t : Tensor or CellField or None
            Reciprocal local time step for ``localEuler``.

        Returns
        -------
        FvMatrix
            Time-derivative matrix, empty when ``dt`` is omitted.
        """
        memory = None if self.memories is None else self.memories.get(equation)
        return self.scheme.fvm.ddt(
            field, dt, r_delta_t=r_delta_t, memory=memory
        )
