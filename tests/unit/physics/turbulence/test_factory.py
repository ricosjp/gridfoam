"""Turbulence models built from their registered closures."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.turbulence import (
    GENERALIZED,
    K_EPSILON,
    REALIZABLE,
    SIGMA,
    SMAGORINSKY,
    SPALART,
    STOKES,
    WALE,
)

from gridfoam.equation.context import SolverContext
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config.property import TurbulenceConfig
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import FieldName
from gridfoam.meta.term_names import OperatorWeights, production_name
from gridfoam.physics.turbulence.algebraic import (
    AlgebraicTurbulence,
)
from gridfoam.physics.turbulence.eddy_viscosity import (
    SigmaEddyViscosity,
    SmagorinskyEddyViscosity,
    WaleEddyViscosity,
    ZeroEddyViscosity,
)
from gridfoam.physics.turbulence.factory import make_turbulence
from gridfoam.physics.turbulence.interfaces import (
    IEddyViscosity,
    ITurbulenceModel,
)
from gridfoam.physics.turbulence.ras.k_epsilon import (
    EpsilonEquation,
    KEpsilonEddyViscosity,
    RealizableEddyViscosity,
    RealizableEpsilonModel,
    StandardEpsilonModel,
)
from gridfoam.physics.turbulence.ras.spalart_allmaras import (
    SpalartAllmarasEddyViscosity,
    SpalartAllmarasTransport,
)
from gridfoam.physics.turbulence.ras.two_equation import TwoEquationTransport
from gridfoam.physics.turbulence.registry import closure_of

ALL = (STOKES, GENERALIZED, K_EPSILON, REALIZABLE, SPALART, SMAGORINSKY)


@pytest.fixture
def context(
    schemes: FvDiscretization, solution: SolverProvider
) -> SolverContext:
    return SolverContext(schemes, solution)


class TestNumerics:
    @pytest.mark.parametrize(
        ("config", "model", "eddy"),
        [
            (STOKES, AlgebraicTurbulence, ZeroEddyViscosity),
            (GENERALIZED, AlgebraicTurbulence, ZeroEddyViscosity),
            (SMAGORINSKY, AlgebraicTurbulence, SmagorinskyEddyViscosity),
            (WALE, AlgebraicTurbulence, WaleEddyViscosity),
            (SIGMA, AlgebraicTurbulence, SigmaEddyViscosity),
            (K_EPSILON, TwoEquationTransport, KEpsilonEddyViscosity),
            (REALIZABLE, TwoEquationTransport, RealizableEddyViscosity),
            (SPALART, SpalartAllmarasTransport, SpalartAllmarasEddyViscosity),
        ],
    )
    def test_closure_builds_its_model_and_eddy_viscosity_classes(
        self,
        context: SolverContext,
        config: TurbulenceConfig,
        model: type[ITurbulenceModel],
        eddy: type[IEddyViscosity],
    ) -> None:
        built = make_turbulence(config, context)
        assert type(built) is model
        assert type(built.updater.eddy) is eddy  # type: ignore[attr-defined]

    @pytest.mark.parametrize(
        ("config", "sources"),
        [
            (K_EPSILON, StandardEpsilonModel),
            (REALIZABLE, RealizableEpsilonModel),
        ],
    )
    def test_k_epsilon_variants_differ_only_in_their_sources(
        self, context: SolverContext, config: TurbulenceConfig, sources: type
    ) -> None:
        built = make_turbulence(config, context)
        assert isinstance(built, TwoEquationTransport)
        assert isinstance(built.second, EpsilonEquation)
        assert type(built.second.epsilon_sources) is sources

    @pytest.mark.parametrize("config", [K_EPSILON, REALIZABLE, SPALART])
    def test_switched_off_ras_keeps_zero_eddy_viscosity(
        self, context: SolverContext, config: TurbulenceConfig
    ) -> None:
        off = config.model_copy(update={"turbulence": False})
        built = make_turbulence(off, context)
        assert isinstance(built, AlgebraicTurbulence)
        assert isinstance(built.updater.eddy, ZeroEddyViscosity)
        assert not built.updater.needs_gradient

    @pytest.mark.parametrize("config", [K_EPSILON, REALIZABLE, SPALART])
    def test_transported_models_share_the_solver_context_with_the_updater(
        self,
        schemes: FvDiscretization,
        solution: SolverProvider,
        config: TurbulenceConfig,
    ) -> None:
        weights: OperatorWeights = {
            (
                EquationName.TURBULENT_KINETIC_ENERGY,
                production_name(FieldName("k")),
            ): torch.tensor(0.5)
        }
        context = SolverContext(schemes, solution, weights)
        built = make_turbulence(config, context)
        assert built.context is context  # type: ignore[attr-defined]
        assert built.updater.context is context  # type: ignore[attr-defined]

    @pytest.mark.parametrize("config", ALL)
    def test_updater_forms_the_gradient_only_when_the_closure_needs_it(
        self, context: SolverContext, config: TurbulenceConfig
    ) -> None:
        built = make_turbulence(config, context)
        assert built.updater.needs_gradient is (  # type: ignore[attr-defined]
            closure_of(config).info.needs_gradient
        )
