"""Standard and realizable k-epsilon closures.

Both models solve epsilon then k with the same convection, diffusion,
wall treatment and k equation. :class:`KEpsilonFamily` runs that shared
sequence; a subclass supplies only its epsilon sources and ``nut``
formula.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from dataclasses import dataclass
from functools import partial
from typing import ClassVar, override

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.algorithm.result import SolveRecord
from gridfoam.core.fields import CellField, FaceField
from gridfoam.fv.matrix import FvMatrix
from gridfoam.meta.config.property import (
    KEpsilonTurbulence,
    RealizableKETurbulence,
    TurbulenceConfig,
)
from gridfoam.meta.enums import EquationName, SolverGradMode
from gridfoam.meta.field_names import (
    DEPSILON_EFF,
    DK_EFF,
    EPSILON,
    K,
)
from gridfoam.meta.term_names import (
    TermName,
    convection_diffusion_terms,
    ddt_name,
    dilatation_name,
    dissipation_name,
    div_name,
    laplacian_name,
    production_name,
)
from gridfoam.physics.turbulence._tensor import (
    dev_symm,
    double_dot,
    mag_sqr,
    skew,
)
from gridfoam.physics.turbulence.closure import NutInputs, like_scalar
from gridfoam.physics.turbulence.models import TurbulenceModelInfo
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.physics.turbulence.transport._assembly import (
    clamp_and_correct,
    correct_dissipation,
    extrapolated,
    pin_wall_cells,
    require_scalar,
    solve_transport,
    strain_production,
    velocity_divergence,
    velocity_gradient,
    wall_generation,
)
from gridfoam.physics.turbulence.transport.base import TurbulenceTransport
from gridfoam.utils.dimensions import (
    dimTurbulentDissipationRate,
    dimTurbulentKineticEnergy,
)
from gridfoam.utils.safe import small_like


def _k_terms() -> frozenset[TermName]:
    return convection_diffusion_terms(K, DK_EFF) | {
        production_name(K),
        dilatation_name(K),
        dissipation_name(K),
    }


def _epsilon_terms(*, dilatation: bool) -> frozenset[TermName]:
    terms = convection_diffusion_terms(EPSILON, DEPSILON_EFF) | {
        production_name(EPSILON),
        dissipation_name(EPSILON),
    }
    if dilatation:
        terms = terms | {dilatation_name(EPSILON)}
    return terms


@dataclass(frozen=True)
class EpsilonSourceInputs:
    """Fields an epsilon source may read, after the wall pinning.

    Attributes
    ----------
    gradient : Tensor
        ``grad(U)`` of shape ``(cells, 3, 3)``.
    divergence : Tensor
        ``div(phi)`` per cell.
    k : CellField
        Bounded turbulent kinetic energy.
    epsilon : CellField
        Bounded dissipation with wall cells pinned.
    generation : Tensor
        Production ``G`` of the k equation, wall cells included.
    nu : Tensor
        Molecular viscosity per cell.
    """

    gradient: Float[Tensor, " C 3 3"]
    divergence: Float[Tensor, " C"]
    k: CellField
    epsilon: CellField
    generation: Float[Tensor, " C"]
    nu: Float[Tensor, " C"]


class KEpsilonFamily[C: (KEpsilonTurbulence, RealizableKETurbulence)](
    TurbulenceTransport[C]
):
    """Epsilon then k transport shared by the k-epsilon closures.

    The sequence follows OpenFOAM ``kEpsilon::correct``: bound the
    fields, form ``G`` from the lagged ``nut`` and the wall law, pin the
    epsilon wall cells, solve epsilon, solve k, then rebuild ``nut``.
    Subclasses provide :meth:`epsilon_sources` and ``eddy_viscosity``.
    """

    @abstractmethod
    def epsilon_sources(
        self, inputs: EpsilonSourceInputs
    ) -> dict[TermName, FvMatrix]:
        """Production, dissipation and optional dilatation of epsilon.

        Parameters
        ----------
        inputs : EpsilonSourceInputs
            Fields after bounding and wall pinning.

        Returns
        -------
        dict of TermName to FvMatrix
            Source matrices keyed by the names listed in ``info.terms``.
        """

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
        """Advance k-epsilon and refresh the eddy viscosity.

        Parameters
        ----------
        velocity : CellField
            Velocity after the pressure correction, used to form the
            strain.
        phi : FaceField
            Scalar volume flux for convection and inlet/outlet correction.
        state : TurbulenceState
            Previous ``k``, ``epsilon``, ``nut`` and molecular viscosity.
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
            Updated ``k`` and ``epsilon``, rebuilt ``nut`` and
            ``nu_eff``, and the linear-solve records.
        """
        model = self.config
        grad_u = velocity_gradient(velocity, phi, self.scheme)
        # Bound k, evaluate the epsilon walls with that k, and lag nut.
        k = clamp_and_correct(require_scalar(state.get(K), K), model.k_min, phi)
        epsilon = clamp_and_correct(
            require_scalar(state.get(EPSILON), EPSILON),
            model.epsilon_min,
            phi,
            partial(correct_dissipation, phi=phi, nu=state.nu, k=k),
        )
        bounded = state.with_transported({K: k, EPSILON: epsilon})
        nut = self.lagged_nut(bounded, velocity, phi, grad_u)
        generation = wall_generation(
            nut.data * strain_production(grad_u),
            velocity,
            state.nu,
            nut,
            k,
            epsilon,
        )
        nu = state.nu.data
        sigmak = nu.new_full((), model.sigmak)
        sigma_eps = nu.new_full((), model.sigma_eps)
        epsilon_gamma = extrapolated(
            epsilon, nu + nut.data / sigma_eps, DEPSILON_EFF
        )
        k_gamma = extrapolated(k, nu + nut.data / sigmak, DK_EFF)
        epsilon, fixed = pin_wall_cells(epsilon, phi, nu=state.nu, k=k)
        div_u = velocity_divergence(phi)
        fvm = self.scheme.fvm
        epsilon, epsilon_perf = solve_transport(
            epsilon,
            {
                ddt_name(epsilon.name): self.ddt(
                    epsilon, EquationName.DISSIPATION_RATE, dt, r_delta_t
                ),
                div_name(epsilon.name): fvm.div(phi, epsilon),
                laplacian_name(
                    epsilon.name, epsilon_gamma.name
                ): -fvm.laplacian(epsilon_gamma, epsilon),
                **self.epsilon_sources(
                    EpsilonSourceInputs(
                        grad_u, div_u, k, epsilon, generation, nu
                    )
                ),
            },
            phi,
            self.solution,
            self.operators,
            equation_name=EquationName.DISSIPATION_RATE,
            final=final,
            grad_mode=grad_mode,
            floor=model.epsilon_min,
            correct_boundaries=partial(
                correct_dissipation, phi=phi, nu=state.nu, k=k
            ),
            fixed=fixed,
        )
        zero = FvMatrix.zeros(velocity.grid, ())
        volume = velocity.grid.cell_volumes
        k, k_perf = solve_transport(
            k,
            {
                ddt_name(k.name): self.ddt(
                    k, EquationName.TURBULENT_KINETIC_ENERGY, dt, r_delta_t
                ),
                div_name(k.name): fvm.div(phi, k),
                laplacian_name(k.name, k_gamma.name): -fvm.laplacian(
                    k_gamma, k
                ),
                production_name(K): zero.add_source(volume * generation),
                dilatation_name(K): zero.susp((2.0 / 3.0) * div_u, k.data),
                dissipation_name(K): zero.sp(epsilon.data / k.data),
            },
            phi,
            self.solution,
            self.operators,
            equation_name=EquationName.TURBULENT_KINETIC_ENERGY,
            final=final,
            grad_mode=grad_mode,
            floor=model.k_min,
        )
        return self.rebuild(
            state,
            velocity,
            phi,
            transported={K: k, EPSILON: epsilon},
            gradient=grad_u,
            performances=(
                SolveRecord(epsilon.name, epsilon_perf),
                SolveRecord(k.name, k_perf),
            ),
        )


class KEpsilonTransport(KEpsilonFamily[KEpsilonTurbulence]):
    """Standard k-epsilon (OpenFOAM ``kEpsilon``)."""

    info: ClassVar[TurbulenceModelInfo] = TurbulenceModelInfo(
        transported=(K, EPSILON),
        dimensions={
            K: dimTurbulentKineticEnergy,
            EPSILON: dimTurbulentDissipationRate,
        },
        terms={
            EquationName.TURBULENT_KINETIC_ENERGY: _k_terms(),
            EquationName.DISSIPATION_RATE: _epsilon_terms(dilatation=True),
        },
    )

    @override
    @classmethod
    def eddy_viscosity(
        cls, config: TurbulenceConfig, inputs: NutInputs
    ) -> Float[Tensor, " C"]:
        """``nut = Cmu k^2 / epsilon``.

        Parameters
        ----------
        config : TurbulenceConfig
            ``KEpsilonTurbulence`` supplying ``Cmu``.
        inputs : NutInputs
            ``k`` and ``epsilon``.

        Returns
        -------
        Tensor
            ``nut`` per cell.
        """
        assert isinstance(config, KEpsilonTurbulence)
        k = inputs.field(K, dimTurbulentKineticEnergy).data
        epsilon = inputs.field(EPSILON, dimTurbulentDissipationRate).data
        return k.new_full((), config.Cmu) * k * k / epsilon

    @override
    def epsilon_sources(
        self, inputs: EpsilonSourceInputs
    ) -> dict[TermName, FvMatrix]:
        model = self.config
        nu = inputs.nu
        c1 = nu.new_full((), model.C1)
        c2 = nu.new_full((), model.C2)
        c3 = nu.new_full((), model.C3)
        k, epsilon = inputs.k.data, inputs.epsilon.data
        zero = FvMatrix.zeros(inputs.k.grid, ())
        volume = inputs.k.grid.cell_volumes
        return {
            # C1 G epsilon / k with the G of the k equation, so the two
            # productions agree whatever nut holds.
            production_name(EPSILON): zero.add_source(
                volume * (c1 * inputs.generation * epsilon / k)
            ),
            dilatation_name(EPSILON): zero.susp(
                ((2.0 / 3.0) * c1 - c3) * inputs.divergence, epsilon
            ),
            dissipation_name(EPSILON): zero.sp(c2 * epsilon / k),
        }


class RealizableTransport(KEpsilonFamily[RealizableKETurbulence]):
    """Realizable k-epsilon (OpenFOAM ``realizableKE``)."""

    info: ClassVar[TurbulenceModelInfo] = TurbulenceModelInfo(
        transported=(K, EPSILON),
        dimensions={
            K: dimTurbulentKineticEnergy,
            EPSILON: dimTurbulentDissipationRate,
        },
        needs_gradient=True,
        terms={
            EquationName.TURBULENT_KINETIC_ENERGY: _k_terms(),
            EquationName.DISSIPATION_RATE: _epsilon_terms(dilatation=False),
        },
    )

    @override
    @classmethod
    def eddy_viscosity(
        cls, config: TurbulenceConfig, inputs: NutInputs
    ) -> Float[Tensor, " C"]:
        """``nut = Cmu k^2 / epsilon`` with the realizable ``Cmu``.

        Parameters
        ----------
        config : TurbulenceConfig
            ``RealizableKETurbulence`` supplying ``A0``.
        inputs : NutInputs
            ``k``, ``epsilon`` and ``grad(U)``.

        Returns
        -------
        Tensor
            ``nut`` per cell.
        """
        assert isinstance(config, RealizableKETurbulence)
        k = inputs.field(K, dimTurbulentKineticEnergy).data
        epsilon = inputs.field(EPSILON, dimTurbulentDissipationRate).data
        grad = inputs.require_gradient()
        strain = dev_symm(grad)
        s2 = 2.0 * mag_sqr(strain)
        mag_s = torch.sqrt(s2)
        triple = double_dot(torch.matmul(strain, strain), strain)
        w = (2.0 * math.sqrt(2.0)) * triple / (mag_s * s2 + small_like(s2))
        phis = torch.acos(torch.clamp(math.sqrt(6.0) * w, -1.0, 1.0)) / 3.0
        as_ = math.sqrt(6.0) * torch.cos(phis)
        us = torch.sqrt(s2 / 2.0 + mag_sqr(skew(grad)))
        cmu = 1.0 / (k.new_full((), config.A0) + as_ * us * k / epsilon)
        return cmu * k * k / epsilon

    @override
    def epsilon_sources(
        self, inputs: EpsilonSourceInputs
    ) -> dict[TermName, FvMatrix]:
        model = self.config
        k, epsilon = inputs.k.data, inputs.epsilon.data
        mag_s = torch.sqrt(2.0 * mag_sqr(dev_symm(inputs.gradient)))
        eta = mag_s * k / epsilon
        c1 = torch.maximum(eta / (5.0 + eta), like_scalar(0.43, eta))
        c2 = inputs.nu.new_full((), model.C2)
        nu = torch.clamp(inputs.nu, min=0.0)
        denominator = k + torch.sqrt(torch.clamp(nu * epsilon, min=0.0))
        zero = FvMatrix.zeros(inputs.k.grid, ())
        volume = inputs.k.grid.cell_volumes
        return {
            production_name(EPSILON): zero.add_source(
                volume * (c1 * mag_s * epsilon)
            ),
            dissipation_name(EPSILON): zero.sp(c2 * epsilon / denominator),
        }
