"""Case-wide solver settings passed to every stage."""

from __future__ import annotations

import pytest

from gridfoam.equation.context import SolverContext
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import FvSchemesConfig, FvSolutionConfig
from gridfoam.meta.enums import EquationName


def _scheme() -> FvDiscretization:
    return FvDiscretization(
        FvSchemesConfig.model_validate(
            {
                "ddtSchemes": {"default": "Euler"},
                "gradSchemes": {"default": "Gauss linear"},
                "divSchemes": {"default": "Gauss linear"},
                "laplacianSchemes": {"default": "Gauss linear corrected"},
                "interpolationSchemes": {"default": "linear"},
                "snGradSchemes": {"default": "corrected"},
            }
        )
    )


def _solution() -> SolverProvider:
    return SolverProvider(
        FvSolutionConfig.model_validate(
            {"solvers": {"p": {"solver": "PCG", "tolerance": 1e-8}}}
        )
    )


@pytest.fixture
def context() -> SolverContext:
    return SolverContext(
        _scheme(),
        _solution(),
        memories={EquationName.MOMENTUM: CrankNicolsonMemory()},
    )


class TestNumerics:
    def test_memory_is_looked_up_by_equation(
        self, context: SolverContext
    ) -> None:
        assert (
            context.memory(EquationName.MOMENTUM)
            is (context.memories[EquationName.MOMENTUM])
        )
        assert context.memory(EquationName.TEMPERATURE) is None

    def test_steady_copy_drops_only_the_histories(
        self, context: SolverContext
    ) -> None:
        steady = context.without_history()
        assert steady.memory(EquationName.MOMENTUM) is None
        assert steady.scheme is context.scheme
        assert steady.solution is context.solution
        assert steady.operators is context.operators

    def test_defaults_are_empty_and_read_only(self) -> None:
        context = SolverContext(_scheme(), _solution())
        assert dict(context.operators) == {}
        with pytest.raises(TypeError):
            context.memories[EquationName.MOMENTUM] = CrankNicolsonMemory()  # type: ignore[index]
