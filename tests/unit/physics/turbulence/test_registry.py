"""Static registry of the turbulence closures and the metadata it serves."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import pytest
import torch
from pydantic import TypeAdapter
from tests.helpers.grids import make_grid

from gridfoam.core.fields import CellField
from gridfoam.meta.config.property import (
    KEpsilonTurbulence,
    SmagorinskyTurbulence,
    TurbulenceConfig,
)
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import (
    DEPSILON_EFF,
    DK_EFF,
    DNU_TILDA_EFF,
    EPSILON,
    NU_TILDA,
    OMEGA,
    FieldName,
    K,
)
from gridfoam.meta.term_names import (
    cross_diffusion_name,
    ddt_name,
    dilatation_name,
    dissipation_name,
    div_name,
    laplacian_name,
    production_name,
)
from gridfoam.physics.turbulence.ras.k_epsilon import (
    KSourceTerms,
    RealizableEpsilonSources,
    StandardEpsilonSources,
)
from gridfoam.physics.turbulence.ras.spalart_allmaras import (
    NuTildaSourceTerms,
)
from gridfoam.physics.turbulence.registry import (
    TURBULENCE_MODELS,
    model_info,
    solves_transport,
    turbulent_viscosity,
)
from gridfoam.utils.dimensions import (
    dimTurbulentDissipationRate,
    dimTurbulentKineticEnergy,
    dimViscosity,
)

ADAPTER: TypeAdapter[TurbulenceConfig] = TypeAdapter(TurbulenceConfig)

STOKES = {"simulationType": "laminar"}
GENERALIZED = {
    "simulationType": "laminar",
    "model": "generalizedNewtonian",
    "viscosity": {
        "type": "CrossPowerLaw",
        "nu0": 0.4,
        "nuInf": 0.02,
        "m": 3.0,
        "n": 1.5,
    },
}
K_EPSILON = {"simulationType": "RAS", "model": "kEpsilon"}
REALIZABLE = {"simulationType": "RAS", "model": "realizableKE"}
SST = {"simulationType": "RAS", "model": "kOmegaSST"}
SPALART = {"simulationType": "RAS", "model": "SpalartAllmaras"}
SMAGORINSKY = {"simulationType": "LES", "model": "Smagorinsky"}
WALE = {"simulationType": "LES", "model": "WALE"}
SIGMA = {"simulationType": "LES", "model": "sigma"}

K_VALUE = 2.0
EPS_VALUE = 0.5
SHEAR = 2.0


def _model(data: Mapping[str, Any], **overrides: object) -> TurbulenceConfig:
    return ADAPTER.validate_python({**data, **overrides})


class TestErrorHandling:
    @pytest.mark.untyped_input
    def test_unregistered_configuration_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="not a registered turbulence"):
            model_info(object())  # type: ignore[arg-type]


class TestNumerics:
    def test_every_closure_class_is_registered(self) -> None:
        configs = [
            STOKES,
            GENERALIZED,
            K_EPSILON,
            REALIZABLE,
            SST,
            SPALART,
            SMAGORINSKY,
            WALE,
            SIGMA,
        ]
        assert {type(_model(c)) for c in configs} == set(TURBULENCE_MODELS)

    @pytest.mark.parametrize(
        ("config", "transported", "distance", "gradient"),
        [
            (STOKES, (), False, False),
            (GENERALIZED, (), False, True),
            (K_EPSILON, (K, EPSILON), False, False),
            (REALIZABLE, (K, EPSILON), False, True),
            (SST, (K, OMEGA), True, True),
            (SPALART, (NU_TILDA,), True, False),
            (SMAGORINSKY, (), False, True),
            (WALE, (), False, True),
            (SIGMA, (), False, True),
        ],
    )
    def test_requirements_of_each_closure(
        self,
        config: dict[str, object],
        transported: tuple[str, ...],
        distance: bool,
        gradient: bool,
    ) -> None:
        info = model_info(_model(config))
        assert info.transported == transported
        assert info.needs_wall_distance is distance
        assert info.needs_gradient is gradient

    @pytest.mark.parametrize(
        "config", [STOKES, GENERALIZED, SMAGORINSKY, WALE, SIGMA]
    )
    def test_algebraic_closures_have_no_transport_terms(
        self, config: dict[str, object]
    ) -> None:
        assert not model_info(_model(config)).terms

    @pytest.mark.parametrize(
        ("config", "equations"),
        [
            (
                K_EPSILON,
                {
                    EquationName.TURBULENT_KINETIC_ENERGY,
                    EquationName.DISSIPATION_RATE,
                },
            ),
            (
                REALIZABLE,
                {
                    EquationName.TURBULENT_KINETIC_ENERGY,
                    EquationName.DISSIPATION_RATE,
                },
            ),
            (
                SST,
                {
                    EquationName.TURBULENT_KINETIC_ENERGY,
                    EquationName.SPECIFIC_DISSIPATION_RATE,
                },
            ),
            (SPALART, {EquationName.MODIFIED_VISCOSITY}),
        ],
    )
    def test_transport_closures_declare_one_entry_per_equation(
        self, config: dict[str, object], equations: set[EquationName]
    ) -> None:
        assert set(model_info(_model(config)).terms) == equations

    @pytest.mark.parametrize(
        ("config", "equation", "sources", "name", "diffusivity"),
        [
            (
                K_EPSILON,
                EquationName.DISSIPATION_RATE,
                StandardEpsilonSources,
                EPSILON,
                DEPSILON_EFF,
            ),
            (
                REALIZABLE,
                EquationName.DISSIPATION_RATE,
                RealizableEpsilonSources,
                EPSILON,
                DEPSILON_EFF,
            ),
            (
                K_EPSILON,
                EquationName.TURBULENT_KINETIC_ENERGY,
                KSourceTerms,
                K,
                DK_EFF,
            ),
            (
                SPALART,
                EquationName.MODIFIED_VISCOSITY,
                NuTildaSourceTerms,
                NU_TILDA,
                DNU_TILDA_EFF,
            ),
        ],
    )
    def test_declared_terms_include_the_source_and_transport_terms(
        self,
        config: dict[str, object],
        equation: EquationName,
        sources: type[KSourceTerms],
        name: FieldName,
        diffusivity: FieldName,
    ) -> None:
        declared = model_info(_model(config)).terms[equation]
        assert sources.TERM_NAMES <= declared
        assert {
            ddt_name(name),
            div_name(name),
            laplacian_name(name, diffusivity),
        } <= declared

    def test_realizable_epsilon_equation_has_no_dilatation(self) -> None:
        terms = model_info(_model(REALIZABLE)).terms
        standard = model_info(_model(K_EPSILON)).terms
        epsilon = EquationName.DISSIPATION_RATE
        assert dilatation_name(EPSILON) not in terms[epsilon]
        assert terms[epsilon] | {dilatation_name(EPSILON)} == standard[epsilon]
        assert (
            terms[EquationName.TURBULENT_KINETIC_ENERGY]
            == standard[EquationName.TURBULENT_KINETIC_ENERGY]
        )

    def test_sst_omega_equation_declares_cross_diffusion(self) -> None:
        omega_terms = model_info(_model(SST)).terms[
            EquationName.SPECIFIC_DISSIPATION_RATE
        ]
        assert {
            production_name(OMEGA),
            dilatation_name(OMEGA),
            dissipation_name(OMEGA),
            cross_diffusion_name(OMEGA),
        } <= omega_terms

    @pytest.mark.parametrize(
        ("config", "expected"),
        [
            (STOKES, False),
            (GENERALIZED, False),
            (K_EPSILON, True),
            (REALIZABLE, True),
            (SPALART, True),
            (SMAGORINSKY, False),
            (WALE, False),
            (SIGMA, False),
        ],
    )
    def test_only_ras_closures_solve_transport(
        self, config: dict[str, object], expected: bool
    ) -> None:
        assert solves_transport(_model(config)) is expected

    def test_turbulent_viscosity_of_k_epsilon_is_cmu_k2_over_epsilon(
        self,
    ) -> None:
        model = _model(K_EPSILON)
        assert isinstance(model, KEpsilonTurbulence)
        nut = _dispatched_viscosity(model)
        expected = torch.full_like(nut.data, model.Cmu * K_VALUE**2 / EPS_VALUE)
        torch.testing.assert_close(nut.data, expected, rtol=1e-9, atol=0)
        assert nut.name == "nut"

    def test_turbulent_viscosity_of_smagorinsky_uses_the_gradient(
        self,
    ) -> None:
        # Ck^1.5 delta^2 |S| / sqrt(Ce), delta = cubeRootVol by default.
        model = _model(SMAGORINSKY)
        assert isinstance(model, SmagorinskyTurbulence)
        nut = _dispatched_viscosity(model)
        delta = nut.grid.cell_volumes ** (1.0 / 3.0)
        expected = model.ck**1.5 * delta**2 * SHEAR / math.sqrt(model.ce)
        torch.testing.assert_close(nut.data, expected, rtol=1e-9, atol=0)
        assert nut.name == "nut"

    @pytest.mark.parametrize("config", [K_EPSILON, REALIZABLE, SPALART])
    def test_switched_off_ras_solves_nothing(
        self, config: dict[str, object]
    ) -> None:
        model = _model(config, turbulence=False)
        assert solves_transport(model) is False


def _dispatched_viscosity(model: TurbulenceConfig) -> CellField:
    """``turbulent_viscosity`` of ``model`` in uniform simple shear.

    ``k = 2``, ``epsilon = 0.5`` and ``dUx/dy = 2`` in every cell; no
    filter width is passed.
    """
    grid = make_grid()
    nu = CellField.uniform(grid, 1e-3, dimViscosity, name=FieldName("nu"))
    gradient = torch.zeros(grid.num_cells, 3, 3, dtype=torch.float64)
    gradient[:, 0, 1] = SHEAR
    transported = {
        K: CellField.uniform(grid, K_VALUE, dimTurbulentKineticEnergy, name=K),
        EPSILON: CellField.uniform(
            grid, EPS_VALUE, dimTurbulentDissipationRate, name=EPSILON
        ),
    }
    return turbulent_viscosity(
        model, nu, transported=transported, gradient=gradient
    )
