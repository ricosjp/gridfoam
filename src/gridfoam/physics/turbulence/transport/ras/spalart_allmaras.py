"""Spalart-Allmaras closure: modified-viscosity transport and ``nut``."""

from __future__ import annotations

import math
from typing import ClassVar, override

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.algorithm.result import SolveRecord
from gridfoam.core.fields import CellField, FaceField
from gridfoam.fv.matrix import FvMatrix
from gridfoam.meta.config.property import (
    SpalartAllmarasTurbulence,
    TurbulenceConfig,
)
from gridfoam.meta.enums import EquationName, SolverGradMode
from gridfoam.meta.field_names import (
    DNU_TILDA_EFF,
    NU_TILDA,
)
from gridfoam.meta.term_names import (
    convection_diffusion_terms,
    cross_diffusion_name,
    ddt_name,
    destruction_name,
    div_name,
    laplacian_name,
    production_name,
)
from gridfoam.physics.turbulence._tensor import mag_sqr, skew
from gridfoam.physics.turbulence.closure import (
    NutInputs,
    like_scalar,
    require_distance,
)
from gridfoam.physics.turbulence.models import TurbulenceModelInfo
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.physics.turbulence.transport._assembly import (
    clamp_and_correct,
    extrapolated,
    require_scalar,
    solve_transport,
    velocity_gradient,
)
from gridfoam.physics.turbulence.transport.base import TurbulenceTransport
from gridfoam.utils.dimensions import dimViscosity
from gridfoam.utils.safe import small_like


class SpalartAllmarasTransport(TurbulenceTransport[SpalartAllmarasTurbulence]):
    """Transport modified viscosity with the Spalart-Allmaras model."""

    info: ClassVar[TurbulenceModelInfo] = TurbulenceModelInfo(
        transported=(NU_TILDA,),
        dimensions={NU_TILDA: dimViscosity},
        needs_wall_distance=True,
        terms={
            EquationName.MODIFIED_VISCOSITY: convection_diffusion_terms(
                NU_TILDA, DNU_TILDA_EFF
            )
            | {
                production_name(NU_TILDA),
                cross_diffusion_name(NU_TILDA),
                destruction_name(NU_TILDA),
            }
        },
    )

    @override
    @classmethod
    def eddy_viscosity(
        cls, config: TurbulenceConfig, inputs: NutInputs
    ) -> Float[Tensor, " C"]:
        """``nut = nuTilda fv1``.

        Parameters
        ----------
        config : TurbulenceConfig
            ``SpalartAllmarasTurbulence`` supplying ``Cv1``.
        inputs : NutInputs
            ``nuTilda`` and the molecular viscosity.

        Returns
        -------
        Tensor
            ``nut`` per cell.
        """
        assert isinstance(config, SpalartAllmarasTurbulence)
        tilde = inputs.field(NU_TILDA, dimViscosity).data
        nu = inputs.nu.data
        # Same guard as the transport equation, so nu -> 0 cannot give NaN.
        chi = tilde / torch.maximum(nu, small_like(nu))
        chi3 = chi * chi * chi
        cv1 = nu.new_full((), config.Cv1)
        return tilde * chi3 / (chi3 + cv1**3)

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
        transport equation, and rebuilds eddy viscosity
        (OpenFOAM ``SpalartAllmarasBase::correct``).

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
        scheme = self.scheme
        model = self.config
        nu_tilda = clamp_and_correct(
            require_scalar(state.get(NU_TILDA), NU_TILDA), 0.0, phi
        )
        distance = require_distance(state.wall_distance, state.nu)
        grad_u = velocity_gradient(velocity, phi, scheme)
        nu = state.nu.data
        cv1 = nu.new_full((), model.Cv1)
        kappa = nu.new_full((), model.kappa)
        cb1 = nu.new_full((), model.Cb1)
        cb2 = nu.new_full((), model.Cb2)
        sigma_nut = nu.new_full((), model.sigma_nut)
        cs = nu.new_full((), model.Cs)
        cw1 = cb1 / kappa**2 + (1.0 + cb2) / sigma_nut
        chi = nu_tilda.data / torch.maximum(nu, small_like(nu))
        chi3 = chi * chi * chi
        fv1 = chi3 / (chi3 + cv1**3)
        fv2 = 1.0 - chi / (1.0 + chi * fv1)
        ft2 = _ft2(model, chi)
        rotation = math.sqrt(2.0) * torch.sqrt(mag_sqr(skew(grad_u)))
        length = torch.square(kappa * distance)
        stilda = torch.maximum(
            rotation + fv2 * nu_tilda.data / length, cs * rotation
        )
        fw = _fw(model, nu_tilda.data, stilda, distance)
        gamma = extrapolated(
            nu_tilda,
            (nu_tilda.data + nu) / sigma_nut,
            DNU_TILDA_EFF,
        )
        grad_nu = scheme.fvc.grad(nu_tilda)
        cross = (cb2 / sigma_nut) * torch.sum(grad_nu * grad_nu, dim=-1)
        production = cb1 * stilda * nu_tilda.data * (1.0 - ft2)
        destruction = (
            (cw1 * fw - cb1 / kappa**2 * ft2)
            * nu_tilda.data
            / torch.square(distance)
        )
        fvm = scheme.fvm
        zero = FvMatrix.zeros(velocity.grid, ())
        volume = velocity.grid.cell_volumes
        nu_tilda, performance = solve_transport(
            nu_tilda,
            {
                ddt_name(nu_tilda.name): self.ddt(
                    nu_tilda, EquationName.MODIFIED_VISCOSITY, dt, r_delta_t
                ),
                div_name(nu_tilda.name): fvm.div(phi, nu_tilda),
                laplacian_name(nu_tilda.name, gamma.name): -fvm.laplacian(
                    gamma, nu_tilda
                ),
                production_name(NU_TILDA): zero.add_source(
                    volume * (production)
                ),
                cross_diffusion_name(NU_TILDA): zero.add_source(
                    volume * (cross)
                ),
                destruction_name(NU_TILDA): zero.sp(destruction),
            },
            phi,
            self.solution,
            self.operators,
            equation_name=EquationName.MODIFIED_VISCOSITY,
            final=final,
            grad_mode=grad_mode,
            floor=0.0,
        )
        return self.rebuild(
            state,
            velocity,
            phi,
            transported={NU_TILDA: nu_tilda},
            performances=(SolveRecord(nu_tilda.name, performance),),
        )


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
