"""The eddy-viscosity refresh every turbulence model delegates to.

:class:`EddyViscosityUpdater` owns what used to be shared by inheritance:
the closure gradient, ``nut`` with its wall functions, the lagged ``nut``
of a transport equation and the viscosity handed to momentum. Each model
holds one and calls it; none subclasses it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, final

from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolverContext
from gridfoam.meta.config.property import TurbulenceConfig
from gridfoam.meta.field_names import NU_EFF, NU_MOLECULAR, FieldName, K
from gridfoam.physics.flow.viscosity import molecular_viscosity
from gridfoam.physics.turbulence._fields import extrapolated
from gridfoam.physics.turbulence._kinematics import velocity_gradient
from gridfoam.physics.turbulence._wall import correct_nut_boundary
from gridfoam.physics.turbulence.eddy_viscosity import turbulent_viscosity_field
from gridfoam.physics.turbulence.interfaces import IEddyViscosity, NutInputs
from gridfoam.physics.turbulence.state import TurbulenceState

if TYPE_CHECKING:
    from gridfoam.linalg.performance import SolveRecord


@final
class EddyViscosityUpdater:
    """``nut`` and ``nuEff`` of one closure from the current fields.

    Parameters
    ----------
    config : TurbulenceConfig
        Closure settings: the ``turbulence`` switch and, for a
        generalized-Newtonian case, the molecular viscosity model.
    context : SolverContext
        Discretisation used for ``grad(U)``.
    eddy : IEddyViscosity
        ``nut`` formula of the closure.
    needs_gradient : bool
        The formula or the molecular viscosity reads ``grad(U)``.
    """

    def __init__(
        self,
        config: TurbulenceConfig,
        context: SolverContext,
        eddy: IEddyViscosity,
        *,
        needs_gradient: bool,
    ) -> None:
        self.config = config
        self.context = context
        self.eddy = eddy
        self.needs_gradient = needs_gradient

    def gradient(
        self, velocity: CellField, phi: FaceField
    ) -> Float[Tensor, " C 3 3"] | None:
        """``grad(U)`` when the closure reads it, else ``None``.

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
        if self.needs_gradient:
            return velocity_gradient(velocity, phi, self.context.scheme)
        return None

    def turbulent_viscosity(
        self,
        state: TurbulenceState,
        gradient: Float[Tensor, " C 3 3"] | None,
    ) -> CellField:
        """``nut`` of the closure from ``state``, without patch values.

        Parameters
        ----------
        state : TurbulenceState
            Molecular viscosity, transported fields and wall distance.
        gradient : Tensor or None
            ``grad(U)`` of shape ``(cells, 3, 3)``.

        Returns
        -------
        CellField
            ``nut``, zero when ``turbulence`` is switched off.
        """
        inputs = NutInputs(
            state.nu,
            state.transported,
            gradient=gradient,
            wall_distance=state.wall_distance,
        )
        return turbulent_viscosity_field(self.config, self.eddy, inputs)

    def momentum_viscosity(
        self,
        state: TurbulenceState,
        velocity: CellField,
        phi: FaceField,
    ) -> TurbulenceState:
        """Return stored ``nu_eff``, or build ``nut`` and ``nu_eff`` once.

        Parameters
        ----------
        state : TurbulenceState
            Molecular viscosity and any transported fields.
        velocity : CellField
            Velocity read by the closure and the wall functions.
        phi : FaceField
            Scalar volume flux used to correct inlet/outlet boundaries.

        Returns
        -------
        TurbulenceState
            ``state`` with ``nut`` and ``nu_eff`` filled in.
        """
        if state.nu_eff is not None:
            return state
        return self.rebuild(
            state,
            velocity,
            phi,
            gradient=self.gradient(velocity, phi),
            performances=state.performances,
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
            self.turbulent_viscosity(state, gradient),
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

    def lagged(
        self,
        state: TurbulenceState,
        velocity: CellField,
        phi: FaceField,
        gradient: Float[Tensor, " C 3 3"] | None,
    ) -> CellField:
        """``nut`` lagged from the previous corrector, else the closure.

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
            nut = self.turbulent_viscosity(state, gradient)
        return correct_nut_boundary(
            nut,
            state.nut,
            velocity=velocity,
            phi=phi,
            nu=state.nu,
            k=state.get(K),
        )
