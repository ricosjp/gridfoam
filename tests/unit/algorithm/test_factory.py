"""Selection of the pressure–velocity driver from ``fvSolution``."""

from __future__ import annotations

import pytest

from gridfoam.algorithm.factory import make_flow_algorithm
from gridfoam.algorithm.pimple import Pimple
from gridfoam.algorithm.piso import Piso
from gridfoam.algorithm.simple import Simple
from gridfoam.equation.context import SolverContext
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import FvSchemesConfig, FvSolutionConfig

_SOLVERS = {
    "p": {"solver": "PCG", "preconditioner": "DIC", "tolerance": 1e-8},
    "U": {"solver": "PBiCGStab", "preconditioner": "DILU", "tolerance": 1e-8},
}


def _context(config: FvSolutionConfig) -> SolverContext:
    return SolverContext(_schemes(), SolverProvider(config))


def _schemes() -> FvDiscretization:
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


def _solution(algorithm: dict[str, object]) -> FvSolutionConfig:
    return FvSolutionConfig.model_validate({"solvers": _SOLVERS, **algorithm})


class TestSelection:
    @pytest.mark.parametrize(
        ("key", "expected"),
        [("SIMPLE", Simple), ("PISO", Piso), ("PIMPLE", Pimple)],
    )
    def test_named_algorithm_is_built(
        self, key: str, expected: type[object]
    ) -> None:
        config = _solution({key: {}})
        algorithm = make_flow_algorithm(_context(config), config)
        assert type(algorithm) is expected

    def test_simple_keeps_its_settings(self) -> None:
        config = _solution(
            {"SIMPLE": {"nNonOrthogonalCorrectors": 2, "consistent": True}}
        )
        algorithm = make_flow_algorithm(_context(config), config)
        assert isinstance(algorithm, Simple)
        assert algorithm.config is config.SIMPLE
        assert algorithm.config.n_non_orthogonal_correctors == 2
        assert algorithm.config.consistent

    def test_pimple_keeps_its_settings(self) -> None:
        config = _solution({"PIMPLE": {"nOuterCorrectors": 3}})
        algorithm = make_flow_algorithm(_context(config), config)
        assert isinstance(algorithm, Pimple)
        assert algorithm.config.n_outer_correctors == 3


class TestErrorHandling:
    def test_no_algorithm(self) -> None:
        config = _solution({})
        with pytest.raises(ValueError, match="requires one of"):
            make_flow_algorithm(_context(config), config)

    def test_two_algorithms_rejected_by_config(self) -> None:
        with pytest.raises(ValueError, match="only one of"):
            _solution({"SIMPLE": {}, "PISO": {}})
