"""Spalart-Allmaras closure: modified-viscosity transport and ``nut``."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from typing import ClassVar, final, override

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolverContext
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.performance import SolveRecord
from gridfoam.meta.config.property import (
    SpalartAllmarasTurbulence,
)
from gridfoam.meta.enums import EquationName, SolverGradMode
from gridfoam.meta.field_names import (
    DNU_TILDA_EFF,
    NU_TILDA,
)
from gridfoam.meta.term_names import (
    TermName,
    cross_diffusion_name,
    destruction_name,
    production_name,
)
from gridfoam.physics.turbulence._fields import (
    clamp_and_correct,
    extrapolated,
    require_scalar,
)
from gridfoam.physics.turbulence._kinematics import velocity_gradient
from gridfoam.physics.turbulence._tensor import mag_sqr, skew
from gridfoam.physics.turbulence.closure import TurbulenceClosure
from gridfoam.physics.turbulence.eddy_viscosity import (
    like_scalar,
    require_distance,
)
from gridfoam.physics.turbulence.equation import (
    TurbulenceTransportEquation,
    transport_term_names,
)
from gridfoam.physics.turbulence.info import TurbulenceModelInfo
from gridfoam.physics.turbulence.interfaces import (
    IEddyViscosity,
    ISourceTerms,
    ITurbulenceModel,
    NutInputs,
)
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.physics.turbulence.updater import EddyViscosityUpdater
from gridfoam.utils.dimensions import dimViscosity
from gridfoam.utils.safe import small_like


@final
class NuTildaSourceTerms(ISourceTerms):
    """Production, cross diffusion and wall destruction of ``nuTilda``.

    The destruction term is linearised as ``a nuTilda - (a - D) nuTilda_old``
    (see ``_newton_split``).  Both parts belong to the destruction term, so
    a term weight scales ``D nuTilda`` as a whole and the production term
    stays ``P``.

    Parameters
    ----------
    production : Tensor
        ``Cb1 (1 - ft2) S~ nuTilda`` per cell.
    cross : Tensor
        ``Cb2 / sigma |grad(nuTilda)|^2`` per cell.
    destruction : Tensor
        Implicit wall-destruction coefficient ``a`` per cell.
    deferred : Tensor
        Explicit part ``(a - D) nuTilda_old`` of the destruction term per
        cell, zero where ``a = D``.
    """

    TERM_NAMES: ClassVar[frozenset[TermName]] = frozenset(
        {
            production_name(NU_TILDA),
            cross_diffusion_name(NU_TILDA),
            destruction_name(NU_TILDA),
        }
    )

    def __init__(
        self,
        production: Float[Tensor, " C"],
        cross: Float[Tensor, " C"],
        destruction: Float[Tensor, " C"],
        deferred: Float[Tensor, " C"],
    ) -> None:
        self.production = production
        self.cross = cross
        self.destruction = destruction
        self.deferred = deferred

    @property
    @override
    def term_names(self) -> frozenset[TermName]:
        return self.TERM_NAMES

    @override
    def terms(self, field: CellField) -> dict[TermName, FvMatrix]:
        zero = FvMatrix.zeros(field.grid, ())
        volume = field.grid.cell_volumes
        return {
            production_name(NU_TILDA): zero.add_source(
                volume * (self.production)
            ),
            cross_diffusion_name(NU_TILDA): zero.add_source(
                volume * (self.cross)
            ),
            destruction_name(NU_TILDA): zero.sp(self.destruction).add_source(
                volume * self.deferred
            ),
        }


@final
class SpalartAllmarasEddyViscosity(IEddyViscosity):
    """``nut = nuTilda fv1``.

    Parameters
    ----------
    config : SpalartAllmarasTurbulence
        ``Cv1``.
    """

    def __init__(self, config: SpalartAllmarasTurbulence) -> None:
        self.config = config

    @override
    def evaluate(self, inputs: NutInputs) -> Float[Tensor, " C"]:
        tilde = inputs.field(NU_TILDA, dimViscosity).data
        nu = inputs.nu.data
        # Same guard as the transport equation, so nu -> 0 cannot give NaN.
        chi = tilde / torch.maximum(nu, small_like(nu))
        chi3 = chi * chi * chi
        cv1 = nu.new_full((), self.config.Cv1)
        return tilde * chi3 / (chi3 + cv1**3)


@final
class SpalartAllmarasTransport(ITurbulenceModel):
    """Transport modified viscosity with the Spalart-Allmaras model.

    Parameters
    ----------
    config : SpalartAllmarasTurbulence
        Model coefficients.
    context : SolverContext
        Discretisation, solvers, term weights and time histories.
    updater : EddyViscosityUpdater
        ``nut`` refresh of the closure.
    """

    def __init__(
        self,
        config: SpalartAllmarasTurbulence,
        context: SolverContext,
        updater: EddyViscosityUpdater,
    ) -> None:
        self.config = config
        self.context = context
        self.updater = updater

    @override
    def momentum_viscosity(
        self,
        state: TurbulenceState,
        velocity: CellField,
        phi: FaceField,
    ) -> TurbulenceState:
        return self.updater.momentum_viscosity(state, velocity, phi)

    @override
    def correct(
        self,
        velocity: CellField,
        phi: FaceField,
        state: TurbulenceState,
        *,
        dt: float | None = None,
        r_delta_t: Tensor | CellField | None = None,
        final: bool = False,
        grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
    ) -> TurbulenceState:
        """Advance Spalart–Allmaras ``nuTilda`` and refresh ``nut``.

        Forms rotation-based production and wall destruction with
        ``dTilda = y``, adds the ``Cb2`` cross-diffusion term, solves the
        transport equation, and rebuilds eddy viscosity, in the order of
        OpenFOAM ``SpalartAllmarasBase::correct``.  Unlike OpenFOAM, the
        destruction takes its implicit coefficient from the slope of the
        net source (``_newton_split``), which removes the two-step cycle
        of a wall-resolved column.

        Parameters
        ----------
        velocity : CellField
            Velocity after the pressure correction, used to form the
            rotation rate.
        phi : FaceField
            Scalar volume flux for convection and inlet/outlet correction.
        state : TurbulenceState
            ``nuTilda``, the molecular viscosity and the wall distance.
        dt : float, optional
            Time-step width passed to ``ddt``, or ``None`` to omit it.
        r_delta_t : Tensor or CellField, optional
            Cell-wise inverse time steps for ``localEuler``.
        final : bool, optional
            Select the ``Final`` solver and relaxation entries.
        grad_mode : SolverGradMode, optional
            ``adjoint`` uses one transposed solve, and ``unrolled``
            records a Krylov iteration.

        Returns
        -------
        TurbulenceState
            Updated ``nuTilda``, rebuilt ``nut`` and ``nu_eff``, and the
            linear-solve record.
        """
        scheme = self.context.scheme
        model = self.config
        nu_tilda = clamp_and_correct(
            require_scalar(state.get(NU_TILDA), NU_TILDA), 0.0, phi
        )
        distance = require_distance(state.wall_distance, state.nu)
        grad_u = velocity_gradient(velocity, phi, scheme)
        nu = state.nu.data
        cb2 = nu.new_full((), model.Cb2)
        sigma_nut = nu.new_full((), model.sigma_nut)
        rotation = math.sqrt(2.0) * torch.sqrt(mag_sqr(skew(grad_u)))
        balance = partial(
            _balance, model, nu=nu, rotation=rotation, distance=distance
        )
        production, lagged = balance(nu_tilda.data)
        destruction, deferred = _newton_split(balance, nu_tilda.data, lagged)
        gamma = extrapolated(
            nu_tilda,
            (nu_tilda.data + nu) / sigma_nut,
            DNU_TILDA_EFF,
        )
        grad_nu = scheme.fvc.grad(nu_tilda)
        cross = (cb2 / sigma_nut) * torch.sum(grad_nu * grad_nu, dim=-1)
        equation = TurbulenceTransportEquation(
            EquationName.MODIFIED_VISCOSITY,
            self.context,
            phi,
            gamma,
            NuTildaSourceTerms(production, cross, destruction, deferred),
            floor=0.0,
        )
        solved = equation.solve(
            nu_tilda,
            self.context.solution,
            dt=dt,
            final=final,
            r_delta_t=r_delta_t,
            memory=self.context.memory(EquationName.MODIFIED_VISCOSITY),
            grad_mode=grad_mode,
        )
        nu_tilda, performance = solved.field, solved.performance
        return self.updater.rebuild(
            state,
            velocity,
            phi,
            transported={NU_TILDA: nu_tilda},
            performances=(SolveRecord(nu_tilda.name, performance),),
        )


def _balance(
    model: SpalartAllmarasTurbulence,
    nu_tilda: Float[Tensor, " C"],
    *,
    nu: Float[Tensor, " C"],
    rotation: Float[Tensor, " C"],
    distance: Float[Tensor, " C"],
) -> tuple[Float[Tensor, " C"], Float[Tensor, " C"]]:
    """Production and destruction coefficient of ``nuTilda``.

    Every factor depends on the cell value of ``nuTilda`` only, since the
    rotation rate and the wall distance are fixed during one correction.

    Parameters
    ----------
    model : SpalartAllmarasTurbulence
        Model coefficients.
    nu_tilda : Tensor
        Modified viscosity per cell.
    nu : Tensor
        Molecular viscosity per cell.
    rotation : Tensor
        Rotation rate ``Omega`` per cell.
    distance : Tensor
        Wall distance per cell.

    Returns
    -------
    tuple of Tensor
        ``P = Cb1 (1 - ft2) S~ nuTilda`` and
        ``D = (Cw1 fw - Cb1/kappa^2 ft2) nuTilda / y^2``, so the
        destruction is ``D nuTilda``.
    """
    cv1 = nu.new_full((), model.Cv1)
    kappa = nu.new_full((), model.kappa)
    cb1 = nu.new_full((), model.Cb1)
    cb2 = nu.new_full((), model.Cb2)
    sigma_nut = nu.new_full((), model.sigma_nut)
    cs = nu.new_full((), model.Cs)
    cw1 = cb1 / kappa**2 + (1.0 + cb2) / sigma_nut
    chi = nu_tilda / torch.maximum(nu, small_like(nu))
    chi3 = chi * chi * chi
    fv1 = chi3 / (chi3 + cv1**3)
    fv2 = 1.0 - chi / (1.0 + chi * fv1)
    ft2 = _ft2(model, chi)
    length = torch.square(kappa * distance)
    stilda = torch.maximum(rotation + fv2 * nu_tilda / length, cs * rotation)
    fw = _fw(model, nu_tilda, stilda, distance)
    production = cb1 * stilda * nu_tilda * (1.0 - ft2)
    destruction = (
        (cw1 * fw - cb1 / kappa**2 * ft2) * nu_tilda / torch.square(distance)
    )
    return production, destruction


def _newton_split(
    balance: Callable[
        [Float[Tensor, " C"]],
        tuple[Float[Tensor, " C"], Float[Tensor, " C"]],
    ],
    nu_tilda: Float[Tensor, " C"],
    lagged: Float[Tensor, " C"],
) -> tuple[Float[Tensor, " C"], Float[Tensor, " C"]]:
    """Linearise the wall destruction of ``nuTilda`` with a Newton slope.

    OpenFOAM evaluates ``fw`` and ``S~`` at the old ``nuTilda`` and treats
    only ``D nuTilda`` implicitly.  Near the wall the net source
    ``N = P - D nuTilda`` can fall more than twice as fast as ``D``; that
    lagged map then overshoots and settles into a two-step cycle.  Here
    the implicit coefficient is ``a = max(D, -dN/dnuTilda)`` and the
    destruction is written ``a nuTilda - (a - D) nuTilda_old``.  The
    converged solution is unchanged, and ``a >= D`` keeps the explicit
    part bounded by ``P``, so ``nuTilda`` stays non-negative.

    The slope is a linearisation coefficient only, so it is computed
    without gradient tracking.

    Parameters
    ----------
    balance : callable
        ``nuTilda -> (P, D)``, elementwise in the cell value.
    nu_tilda : Tensor
        Current ``nuTilda`` per cell.
    lagged : Tensor
        ``D`` at ``nu_tilda``, the OpenFOAM implicit coefficient.

    Returns
    -------
    tuple of Tensor
        Implicit coefficient ``a`` and explicit part ``(a - D) nuTilda``.
    """

    def net(tilde: Float[Tensor, " C"]) -> Float[Tensor, " C"]:
        production, destruction = balance(tilde)
        return production - destruction * tilde

    with torch.no_grad():
        slope = torch.func.jvp(
            net, (nu_tilda.detach(),), (torch.ones_like(nu_tilda),)
        )[1]
    implicit = torch.maximum(lagged, -slope)
    return implicit, (implicit - lagged) * nu_tilda


def _ft2(
    model: SpalartAllmarasTurbulence,
    chi: Float[Tensor, " C"],
) -> Float[Tensor, " C"]:
    if not model.ft2:
        return torch.zeros_like(chi)
    ct3 = chi.new_full((), model.Ct3)
    ct4 = chi.new_full((), model.Ct4)
    return ct3 * torch.exp(-ct4 * torch.square(chi))


def _fw(
    model: SpalartAllmarasTurbulence,
    nu_tilda: Float[Tensor, " C"],
    stilda: Float[Tensor, " C"],
    distance: Float[Tensor, " C"],
) -> Float[Tensor, " C"]:
    """Wall-destruction shaping function of Spalart–Allmaras.

    Maps the viscous ratio ``r = nuTilda / (S_tilda kappa^2 y^2)`` into
    ``fw``, which modulates near-wall destruction of ``nuTilda``.
    """
    kappa = nu_tilda.new_full((), model.kappa)
    cw2 = nu_tilda.new_full((), model.Cw2)
    cw3 = nu_tilda.new_full((), model.Cw3) ** 6
    length = torch.square(kappa * distance)
    argument = torch.maximum(stilda, small_like(stilda)) * length
    ratio = torch.minimum(nu_tilda / argument, like_scalar(10.0, nu_tilda))
    g = ratio + cw2 * (torch.pow(ratio, 6) - ratio)
    return g * torch.pow((1.0 + cw3) / (torch.pow(g, 6) + cw3), 1.0 / 6.0)


SPALART_ALLMARAS = TurbulenceClosure(
    SpalartAllmarasTurbulence,
    TurbulenceModelInfo(
        transported=(NU_TILDA,),
        dimensions={NU_TILDA: dimViscosity},
        needs_wall_distance=True,
        terms={
            EquationName.MODIFIED_VISCOSITY: transport_term_names(
                NU_TILDA, DNU_TILDA_EFF, NuTildaSourceTerms.TERM_NAMES
            )
        },
    ),
    SpalartAllmarasEddyViscosity,
    SpalartAllmarasTransport,
)
