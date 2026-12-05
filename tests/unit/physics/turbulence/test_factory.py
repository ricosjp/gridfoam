"""Assembly of a turbulence model from its registered closure."""

from __future__ import annotations

from functools import partial

import pytest
import torch
from pydantic import TypeAdapter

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
    RealizableEpsilonSources,
    StandardEpsilonSources,
)
from gridfoam.physics.turbulence.ras.spalart_allmaras import (
    SpalartAllmarasEddyViscosity,
    SpalartAllmarasTransport,
)
from gridfoam.physics.turbulence.ras.two_equation import TwoEquationTransport
from gridfoam.physics.turbulence.registry import closure_of

ADAPTER: TypeAdapter[TurbulenceConfig] = TypeAdapter(TurbulenceConfig)


def _model(**data: object) -> TurbulenceConfig:
    return ADAPTER.validate_python(data)


LAMINAR = _model(simulationType="laminar")
GENERALIZED = _model(
    simulationType="laminar",
    model="generalizedNewtonian",
    viscosity={
        "type": "CrossPowerLaw",
        "nu0": 0.4,
        "nuInf": 0.02,
        "m": 3.0,
        "n": 1.5,
    },
)
K_EPSILON = _model(simulationType="RAS", model="kEpsilon")
REALIZABLE = _model(simulationType="RAS", model="realizableKE")
SPALART = _model(simulationType="RAS", model="SpalartAllmaras")
SMAGORINSKY = _model(simulationType="LES", model="Smagorinsky")
WALE = _model(simulationType="LES", model="WALE")
SIGMA = _model(simulationType="LES", model="sigma")
ALL = (LAMINAR, GENERALIZED, K_EPSILON, REALIZABLE, SPALART, SMAGORINSKY)


@pytest.fixture
def context(
    schemes: FvDiscretization, solution: SolverProvider
) -> SolverContext:
    return SolverContext(schemes, solution)


class TestNumerics:
    @pytest.mark.parametrize(
        ("config", "model", "eddy"),
        [
            (LAMINAR, AlgebraicTurbulence, ZeroEddyViscosity),
            (GENERALIZED, AlgebraicTurbulence, ZeroEddyViscosity),
            (SMAGORINSKY, AlgebraicTurbulence, SmagorinskyEddyViscosity),
            (WALE, AlgebraicTurbulence, WaleEddyViscosity),
            (SIGMA, AlgebraicTurbulence, SigmaEddyViscosity),
            (K_EPSILON, TwoEquationTransport, KEpsilonEddyViscosity),
            (REALIZABLE, TwoEquationTransport, RealizableEddyViscosity),
            (SPALART, SpalartAllmarasTransport, SpalartAllmarasEddyViscosity),
        ],
    )
    def test_closure_wires_its_model_and_formula(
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
            (K_EPSILON, StandardEpsilonSources),
            (REALIZABLE, RealizableEpsilonSources),
        ],
    )
    def test_k_epsilon_variants_differ_only_in_their_sources(
        self, context: SolverContext, config: TurbulenceConfig, sources: type
    ) -> None:
        built = make_turbulence(config, context)
        assert isinstance(built, TwoEquationTransport)
        assert isinstance(built.second, EpsilonEquation)
        factory = built.second.epsilon_sources
        assert isinstance(factory, partial)
        assert factory.func is sources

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
    def test_transported_models_keep_the_context(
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

    def test_gradient_follows_the_closure_info(
        self, context: SolverContext
    ) -> None:
        for config in ALL:
            built = make_turbulence(config, context)
            assert built.updater.needs_gradient is (  # type: ignore[attr-defined]
                closure_of(config).info.needs_gradient
            )


class TestErrorHandling:
    @pytest.mark.untyped_input
    def test_unregistered_closure_is_rejected(
        self, context: SolverContext
    ) -> None:
        with pytest.raises(ValueError, match="not a registered turbulence"):
            make_turbulence(object(), context)  # type: ignore[arg-type]

    def test_closure_rejects_another_configuration(self) -> None:
        with pytest.raises(TypeError, match="is not KEpsilonTurbulence"):
            closure_of(K_EPSILON).narrow(SPALART)
