"""Term names a turbulence equation assembles match what it declares."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from pydantic import TypeAdapter

from gridfoam.equation.context import SolverContext
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config.property import (
    KEpsilonTurbulence,
    RealizableKETurbulence,
    TurbulenceConfig,
)
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import (
    DEPSILON_EFF,
    DK_EFF,
    DNU_TILDA_EFF,
    EPSILON,
    NU_TILDA,
    FieldName,
    K,
)
from gridfoam.meta.term_names import ddt_name, div_name, laplacian_name
from gridfoam.physics.turbulence.transport._assembly import extrapolated
from gridfoam.physics.turbulence.transport.equation import (
    ISourceTerms,
    TurbulenceTransportEquation,
)
from gridfoam.physics.turbulence.transport.ras.k_epsilon import (
    EpsilonSourceInputs,
    KSourceTerms,
    RealizableEpsilonSources,
    StandardEpsilonSources,
)
from gridfoam.physics.turbulence.transport.ras.spalart_allmaras import (
    NuTildaSourceTerms,
)
from gridfoam.physics.turbulence.transport.registry import closure_of
from gridfoam.utils.dimensions import (
    PhlowerDimensionTensor,
    dimTurbulentDissipationRate,
    dimTurbulentKineticEnergy,
    dimViscosity,
)

if TYPE_CHECKING:
    from tests.unit.physics.turbulence.conftest import ShearFlow

ADAPTER: TypeAdapter[TurbulenceConfig] = TypeAdapter(TurbulenceConfig)
STANDARD = ADAPTER.validate_python(
    {"simulationType": "RAS", "model": "kEpsilon"}
)
REALIZABLE = ADAPTER.validate_python(
    {"simulationType": "RAS", "model": "realizableKE"}
)
SPALART = ADAPTER.validate_python(
    {"simulationType": "RAS", "model": "SpalartAllmaras"}
)


def _sources(
    flow: ShearFlow,
) -> dict[str, tuple[ISourceTerms, FieldName, FieldName]]:
    """Each source strategy, its field and diffusivity names."""
    cells = flow.grid.num_cells
    ones = torch.ones(cells, dtype=torch.float64)
    k = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
    epsilon = flow.scalar("epsilon", 1.0, dimTurbulentDissipationRate)
    inputs = EpsilonSourceInputs(
        torch.zeros(cells, 3, 3, dtype=torch.float64), 0 * ones, k, ones, ones
    )
    assert isinstance(STANDARD, KEpsilonTurbulence)
    assert isinstance(REALIZABLE, RealizableKETurbulence)
    return {
        "k": (KSourceTerms(ones, 0 * ones, epsilon), K, DK_EFF),
        "standard": (
            StandardEpsilonSources(STANDARD, inputs),
            EPSILON,
            DEPSILON_EFF,
        ),
        "realizable": (
            RealizableEpsilonSources(REALIZABLE, inputs),
            EPSILON,
            DEPSILON_EFF,
        ),
        "nuTilda": (
            NuTildaSourceTerms(ones, ones, ones),
            NU_TILDA,
            DNU_TILDA_EFF,
        ),
    }


DIMENSIONS: dict[FieldName, PhlowerDimensionTensor] = {
    K: dimTurbulentKineticEnergy,
    EPSILON: dimTurbulentDissipationRate,
    NU_TILDA: dimViscosity,
}


class TestNumerics:
    @pytest.mark.parametrize("key", ["k", "standard", "realizable", "nuTilda"])
    def test_assembled_terms_are_the_declared_ones(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
        key: str,
    ) -> None:
        sources, name, diffusivity = _sources(flow)[key]
        field = flow.scalar(name, 1.0, DIMENSIONS[name])
        gamma = extrapolated(field, field.data, diffusivity)
        equation = TurbulenceTransportEquation(
            EquationName.TURBULENT_KINETIC_ENERGY,
            SolverContext(schemes, solution),
            flow.phi(),
            gamma,
            sources,
            floor=0.0,
        )
        assembled = equation.assemble(field)
        assert set(assembled) == equation.term_names(name)
        assert set(sources.terms(field)) == sources.term_names

    @pytest.mark.parametrize(
        ("config", "equation", "sources", "name", "diffusivity"),
        [
            (
                STANDARD,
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
                STANDARD,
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
    def test_closure_info_is_derived_from_the_sources(
        self,
        config: TurbulenceConfig,
        equation: EquationName,
        sources: type[KSourceTerms],
        name: str,
        diffusivity: str,
    ) -> None:
        declared = closure_of(config).info.terms[equation]
        assert sources.TERM_NAMES <= declared
        assert {
            ddt_name(FieldName(name)),
            div_name(FieldName(name)),
            laplacian_name(FieldName(name), FieldName(diffusivity)),
        } <= declared
