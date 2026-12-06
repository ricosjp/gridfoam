"""Standard and realizable k-epsilon closures.

Both models solve epsilon then k with the same convection, diffusion,
wall treatment and k equation.
:class:`~gridfoam.physics.turbulence.ras.two_equation.TwoEquationTransport`
runs that sequence with :class:`EpsilonEquation`; each closure injects its
epsilon sources and ``nut`` formula.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar, final, override

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.equation.context import SolverContext
from gridfoam.fv.matrix import FvMatrix
from gridfoam.meta.config.property import (
    KEpsilonTurbulence,
    RealizableKETurbulence,
)
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import (
    DEPSILON_EFF,
    DK_EFF,
    EPSILON,
    FieldName,
    K,
)
from gridfoam.meta.term_names import (
    TermName,
    dilatation_name,
    dissipation_name,
    production_name,
)
from gridfoam.physics.turbulence._tensor import (
    dev_symm,
    double_dot,
    mag_sqr,
    skew,
)
from gridfoam.physics.turbulence.closure import TurbulenceClosure
from gridfoam.physics.turbulence.eddy_viscosity import like_scalar
from gridfoam.physics.turbulence.equation import (
    transport_term_names,
)
from gridfoam.physics.turbulence.info import TurbulenceModelInfo
from gridfoam.physics.turbulence.interfaces import (
    IEddyViscosity,
    ISourceTerms,
    ITurbulenceModel,
    NutInputs,
)
from gridfoam.physics.turbulence.ras.interfaces import (
    EpsilonSourceInputs,
    IEpsilonSourceModel,
    ISecondEquation,
    TwoEquationInputs,
    TwoEquationTerms,
)
from gridfoam.physics.turbulence.ras.two_equation import TwoEquationTransport
from gridfoam.physics.turbulence.updater import EddyViscosityUpdater
from gridfoam.utils.dimensions import (
    dimTurbulentDissipationRate,
    dimTurbulentKineticEnergy,
)
from gridfoam.utils.safe import small_like


@final
class KSourceTerms(ISourceTerms):
    """Production, dilatation and dissipation of the k equation.

    Parameters
    ----------
    generation : Tensor
        Production ``G`` per cell, wall cells included.
    divergence : Tensor
        ``div(phi)`` per cell.
    epsilon : CellField
        Dissipation just solved.
    """

    TERM_NAMES: ClassVar[frozenset[TermName]] = frozenset(
        {production_name(K), dilatation_name(K), dissipation_name(K)}
    )

    def __init__(
        self,
        generation: Float[Tensor, " C"],
        divergence: Float[Tensor, " C"],
        epsilon: CellField,
    ) -> None:
        self.generation = generation
        self.divergence = divergence
        self.epsilon = epsilon

    @property
    @override
    def term_names(self) -> frozenset[TermName]:
        return self.TERM_NAMES

    @override
    def terms(self, field: CellField) -> dict[TermName, FvMatrix]:
        zero = FvMatrix.zeros(field.grid, ())
        volume = field.grid.cell_volumes
        return {
            production_name(K): zero.add_source(volume * self.generation),
            dilatation_name(K): zero.susp(
                (2.0 / 3.0) * self.divergence, field.data
            ),
            dissipation_name(K): zero.sp(self.epsilon.data / field.data),
        }


@final
class StandardEpsilonSources(ISourceTerms):
    """Epsilon sources of standard k-epsilon (OpenFOAM ``kEpsilon``).

    Parameters
    ----------
    config : KEpsilonTurbulence
        ``C1``, ``C2`` and ``C3``.
    inputs : EpsilonSourceInputs
        Fields fixed before the epsilon solve.
    """

    TERM_NAMES: ClassVar[frozenset[TermName]] = frozenset(
        {
            production_name(EPSILON),
            dilatation_name(EPSILON),
            dissipation_name(EPSILON),
        }
    )

    def __init__(
        self, config: KEpsilonTurbulence, inputs: EpsilonSourceInputs
    ) -> None:
        self.config = config
        self.inputs = inputs

    @property
    @override
    def term_names(self) -> frozenset[TermName]:
        return self.TERM_NAMES

    @override
    def terms(self, field: CellField) -> dict[TermName, FvMatrix]:
        model, inputs = self.config, self.inputs
        nu = inputs.nu
        c1 = nu.new_full((), model.C1)
        c2 = nu.new_full((), model.C2)
        c3 = nu.new_full((), model.C3)
        k, epsilon = inputs.k.data, field.data
        zero = FvMatrix.zeros(field.grid, ())
        volume = field.grid.cell_volumes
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


@final
class RealizableEpsilonSources(ISourceTerms):
    """Epsilon sources of realizable k-epsilon (``realizableKE``).

    Parameters
    ----------
    config : RealizableKETurbulence
        ``C2``.
    inputs : EpsilonSourceInputs
        Fields fixed before the epsilon solve.
    """

    TERM_NAMES: ClassVar[frozenset[TermName]] = frozenset(
        {production_name(EPSILON), dissipation_name(EPSILON)}
    )

    def __init__(
        self, config: RealizableKETurbulence, inputs: EpsilonSourceInputs
    ) -> None:
        self.config = config
        self.inputs = inputs

    @property
    @override
    def term_names(self) -> frozenset[TermName]:
        return self.TERM_NAMES

    @override
    def terms(self, field: CellField) -> dict[TermName, FvMatrix]:
        model, inputs = self.config, self.inputs
        k, epsilon = inputs.k.data, field.data
        mag_s = torch.sqrt(2.0 * mag_sqr(dev_symm(inputs.gradient)))
        eta = mag_s * k / epsilon
        # Shih et al. (1995), as in OpenFOAM realizableKE: C1 = max(eta /
        # (5 + eta), 0.43).
        c1 = torch.maximum(eta / (5.0 + eta), like_scalar(0.43, eta))
        c2 = inputs.nu.new_full((), model.C2)
        nu = torch.clamp(inputs.nu, min=0.0)
        denominator = k + torch.sqrt(torch.clamp(nu * epsilon, min=0.0))
        zero = FvMatrix.zeros(field.grid, ())
        volume = field.grid.cell_volumes
        return {
            production_name(EPSILON): zero.add_source(
                volume * (c1 * mag_s * epsilon)
            ),
            dissipation_name(EPSILON): zero.sp(c2 * epsilon / denominator),
        }


@final
@dataclass(frozen=True)
class StandardEpsilonModel(IEpsilonSourceModel):
    """Builds :class:`StandardEpsilonSources` from the closure constants.

    Attributes
    ----------
    config : KEpsilonTurbulence
        ``C1``, ``C2`` and ``C3``.
    """

    config: KEpsilonTurbulence

    @override
    def sources(self, inputs: EpsilonSourceInputs) -> ISourceTerms:
        return StandardEpsilonSources(self.config, inputs)


@final
@dataclass(frozen=True)
class RealizableEpsilonModel(IEpsilonSourceModel):
    """Builds :class:`RealizableEpsilonSources` from the closure constants.

    Attributes
    ----------
    config : RealizableKETurbulence
        ``C2``.
    """

    config: RealizableKETurbulence

    @override
    def sources(self, inputs: EpsilonSourceInputs) -> ISourceTerms:
        return RealizableEpsilonSources(self.config, inputs)


@final
class KEpsilonEddyViscosity(IEddyViscosity):
    """``nut = Cmu k^2 / epsilon``.

    Parameters
    ----------
    config : KEpsilonTurbulence
        ``Cmu``.
    """

    def __init__(self, config: KEpsilonTurbulence) -> None:
        self.config = config

    @override
    def evaluate(self, inputs: NutInputs) -> Float[Tensor, " C"]:
        k = inputs.field(K, dimTurbulentKineticEnergy).data
        epsilon = inputs.field(EPSILON, dimTurbulentDissipationRate).data
        return k.new_full((), self.config.Cmu) * k * k / epsilon


@final
class RealizableEddyViscosity(IEddyViscosity):
    """``nut = Cmu k^2 / epsilon`` with the realizable ``Cmu``.

    Parameters
    ----------
    config : RealizableKETurbulence
        ``A0``.
    """

    def __init__(self, config: RealizableKETurbulence) -> None:
        self.config = config

    @override
    def evaluate(self, inputs: NutInputs) -> Float[Tensor, " C"]:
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
        cmu = 1.0 / (k.new_full((), self.config.A0) + as_ * us * k / epsilon)
        return cmu * k * k / epsilon


@final
class EpsilonEquation(ISecondEquation):
    """Epsilon as the second field of the k-epsilon closures.

    The sequence follows OpenFOAM ``kEpsilon::correct``. Standard and
    realizable k-epsilon differ only in ``epsilon_sources`` and in the
    ``nut`` formula of the updater.

    Parameters
    ----------
    config : KEpsilonTurbulence or RealizableKETurbulence
        Bounds and diffusion coefficients shared by both closures.
    epsilon_sources : IEpsilonSourceModel
        Epsilon sources of the closure, such as
        :class:`StandardEpsilonModel`.
    """

    def __init__(
        self,
        config: KEpsilonTurbulence | RealizableKETurbulence,
        epsilon_sources: IEpsilonSourceModel,
    ) -> None:
        self.config = config
        self.epsilon_sources = epsilon_sources

    @property
    @override
    def field(self) -> FieldName:
        return EPSILON

    @property
    @override
    def equation(self) -> EquationName:
        return EquationName.DISSIPATION_RATE

    @property
    @override
    def diffusivity(self) -> FieldName:
        return DEPSILON_EFF

    @property
    @override
    def floor(self) -> float:
        return self.config.epsilon_min

    @property
    @override
    def k_floor(self) -> float:
        return self.config.k_min

    @override
    def terms(self, inputs: TwoEquationInputs) -> TwoEquationTerms:
        model = self.config
        nu = inputs.state.nu.data
        nut = inputs.nut.data
        sigmak = nu.new_full((), model.sigmak)
        sigma_eps = nu.new_full((), model.sigma_eps)
        generation, divergence = inputs.generation, inputs.divergence
        return TwoEquationTerms(
            second_diffusivity=nut / sigma_eps,
            k_diffusivity=nut / sigmak,
            second_sources=self.epsilon_sources.sources(
                EpsilonSourceInputs(
                    inputs.gradient, divergence, inputs.k, generation, nu
                )
            ),
        )

    @override
    def k_sources(
        self, inputs: TwoEquationInputs, solved: CellField
    ) -> ISourceTerms:
        return KSourceTerms(inputs.generation, inputs.divergence, solved)


def _standard_transport(
    config: KEpsilonTurbulence,
    context: SolverContext,
    updater: EddyViscosityUpdater,
) -> ITurbulenceModel:
    """Run standard k-epsilon on the shared two-equation sequence."""
    epsilon = EpsilonEquation(config, StandardEpsilonModel(config))
    return TwoEquationTransport(epsilon, context, updater)


def _realizable_transport(
    config: RealizableKETurbulence,
    context: SolverContext,
    updater: EddyViscosityUpdater,
) -> ITurbulenceModel:
    """Run realizable k-epsilon on the shared two-equation sequence."""
    epsilon = EpsilonEquation(config, RealizableEpsilonModel(config))
    return TwoEquationTransport(epsilon, context, updater)


K_EPSILON = TurbulenceClosure(
    KEpsilonTurbulence,
    TurbulenceModelInfo(
        transported=(K, EPSILON),
        dimensions={
            K: dimTurbulentKineticEnergy,
            EPSILON: dimTurbulentDissipationRate,
        },
        terms={
            EquationName.TURBULENT_KINETIC_ENERGY: transport_term_names(
                K, DK_EFF, KSourceTerms.TERM_NAMES
            ),
            EquationName.DISSIPATION_RATE: transport_term_names(
                EPSILON, DEPSILON_EFF, StandardEpsilonSources.TERM_NAMES
            ),
        },
    ),
    KEpsilonEddyViscosity,
    _standard_transport,
)

REALIZABLE_KE = TurbulenceClosure(
    RealizableKETurbulence,
    TurbulenceModelInfo(
        transported=(K, EPSILON),
        dimensions={
            K: dimTurbulentKineticEnergy,
            EPSILON: dimTurbulentDissipationRate,
        },
        needs_gradient=True,
        terms={
            EquationName.TURBULENT_KINETIC_ENERGY: transport_term_names(
                K, DK_EFF, KSourceTerms.TERM_NAMES
            ),
            EquationName.DISSIPATION_RATE: transport_term_names(
                EPSILON, DEPSILON_EFF, RealizableEpsilonSources.TERM_NAMES
            ),
        },
    ),
    RealizableEddyViscosity,
    _realizable_transport,
)
