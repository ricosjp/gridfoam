"""Selection of a turbulence transport implementation."""

from __future__ import annotations

import pytest
import torch
from pydantic import TypeAdapter

from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config.property import TurbulenceConfig
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import FieldName
from gridfoam.meta.term_names import production_name
from gridfoam.physics.turbulence.transport.algebraic import (
    GeneralizedNewtonianTransport,
    LaminarTransport,
    SigmaTransport,
    SmagorinskyTransport,
    WALETransport,
)
from gridfoam.physics.turbulence.transport.factory import make_turbulence
from gridfoam.physics.turbulence.transport.interfaces import ITurbulenceModel
from gridfoam.physics.turbulence.transport.ras.k_epsilon import (
    KEpsilonTransport,
    RealizableTransport,
)
from gridfoam.physics.turbulence.transport.ras.spalart_allmaras import (
    SpalartAllmarasTransport,
)

ADAPTER: TypeAdapter[TurbulenceConfig] = TypeAdapter(TurbulenceConfig)


def _model(**data: object) -> TurbulenceConfig:
    return ADAPTER.validate_python(data)


LAMINAR = _model(simulationType="laminar")
K_EPSILON = _model(simulationType="RAS", model="kEpsilon")
REALIZABLE = _model(simulationType="RAS", model="realizableKE")
SPALART = _model(simulationType="RAS", model="SpalartAllmaras")


class TestNumerics:
    @pytest.mark.parametrize(
        ("config", "expected"),
        [
            (LAMINAR, LaminarTransport),
            (
                _model(
                    simulationType="laminar",
                    model="generalizedNewtonian",
                    viscosity={
                        "type": "CrossPowerLaw",
                        "nu0": 0.4,
                        "nuInf": 0.02,
                        "m": 3.0,
                        "n": 1.5,
                    },
                ),
                GeneralizedNewtonianTransport,
            ),
            (
                _model(simulationType="LES", model="Smagorinsky"),
                SmagorinskyTransport,
            ),
            (_model(simulationType="LES", model="WALE"), WALETransport),
            (_model(simulationType="LES", model="sigma"), SigmaTransport),
            (K_EPSILON, KEpsilonTransport),
            (REALIZABLE, RealizableTransport),
            (SPALART, SpalartAllmarasTransport),
        ],
    )
    def test_closure_selects_its_implementation(
        self,
        schemes: FvDiscretization,
        solution: SolverProvider,
        config: TurbulenceConfig,
        expected: type[ITurbulenceModel],
    ) -> None:
        model = make_turbulence(config, schemes, solution)
        assert type(model) is expected

    @pytest.mark.parametrize("simulation", [K_EPSILON, REALIZABLE, SPALART])
    def test_switched_off_ras_is_laminar(
        self,
        schemes: FvDiscretization,
        solution: SolverProvider,
        simulation: TurbulenceConfig,
    ) -> None:
        off = simulation.model_copy(update={"turbulence": False})
        assert type(make_turbulence(off, schemes, solution)) is (
            LaminarTransport
        )

    @pytest.mark.parametrize(
        "config", [LAMINAR, K_EPSILON, REALIZABLE, SPALART]
    )
    def test_settings_are_stored_on_the_model(
        self,
        schemes: FvDiscretization,
        solution: SolverProvider,
        config: TurbulenceConfig,
    ) -> None:
        weights = {
            (
                EquationName.TURBULENT_KINETIC_ENERGY,
                production_name(FieldName("k")),
            ): (torch.tensor(0.5))
        }
        model = make_turbulence(
            config, schemes, solution, operators=weights, memories={}
        )
        assert model.config is config  # type: ignore[attr-defined]
        assert model.scheme is schemes  # type: ignore[attr-defined]
        assert model.solution is solution  # type: ignore[attr-defined]
        assert model.operators == weights  # type: ignore[attr-defined]
        assert model.memories == {}  # type: ignore[attr-defined]

    def test_missing_operators_become_an_empty_mapping(
        self, schemes: FvDiscretization, solution: SolverProvider
    ) -> None:
        model = make_turbulence(K_EPSILON, schemes, solution)
        assert model.operators == {}  # type: ignore[attr-defined]
        assert model.memories is None  # type: ignore[attr-defined]

    def test_every_model_follows_the_contract(
        self, schemes: FvDiscretization, solution: SolverProvider
    ) -> None:
        for config in (LAMINAR, K_EPSILON, REALIZABLE, SPALART):
            assert isinstance(
                make_turbulence(config, schemes, solution), ITurbulenceModel
            )


class TestErrorHandling:
    def test_unregistered_closure_is_rejected(
        self, schemes: FvDiscretization, solution: SolverProvider
    ) -> None:
        with pytest.raises(ValueError, match="not a registered turbulence"):
            make_turbulence(object(), schemes, solution)  # type: ignore[arg-type]
