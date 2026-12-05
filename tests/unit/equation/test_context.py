"""Case-wide solver settings passed to every stage."""

from __future__ import annotations

import pytest

from gridfoam.equation.context import SolverContext, TimeLevel
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import FvSchemesConfig, FvSolutionConfig
from gridfoam.meta.field_names import TEMPERATURE, VELOCITY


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


class TestNumerics:
    def test_memory_is_looked_up_by_the_unknown(self) -> None:
        memory = CrankNicolsonMemory()
        time = TimeLevel(0.1, memories={VELOCITY: memory})
        assert time.memory(VELOCITY) is memory
        assert time.memory(TEMPERATURE) is None

    def test_time_level_defaults_to_steady(self) -> None:
        time = TimeLevel()
        assert time.dt is None
        assert time.r_delta_t is None
        with pytest.raises(TypeError):
            time.memories[VELOCITY] = CrankNicolsonMemory()  # type: ignore[index]

    def test_defaults_are_empty_and_read_only(self) -> None:
        context = SolverContext(_scheme(), _solution())
        assert dict(context.operators) == {}
        with pytest.raises(TypeError):
            context.operators[("momentum", "ddt(U)")] = 0.0  # type: ignore[index]
