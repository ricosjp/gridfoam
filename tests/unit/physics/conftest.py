"""Discretisation and solver settings shared by the physics tests."""

from __future__ import annotations

import pytest

from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import FvSchemesConfig, FvSolutionConfig


@pytest.fixture
def schemes() -> FvDiscretization:
    """Linear Gauss schemes for every operator."""
    return FvDiscretization(
        FvSchemesConfig.model_validate(
            {
                "ddtSchemes": {"default": "Euler"},
                "gradSchemes": {"default": "Gauss linear"},
                "divSchemes": {"default": "Gauss linear"},
                "laplacianSchemes": {"default": "Gauss linear orthogonal"},
                "snGradSchemes": {"default": "orthogonal"},
                "interpolationSchemes": {"default": "linear"},
            }
        )
    )


@pytest.fixture(params=[None, 0.05], ids=["steady", "transient"])
def dt(request: pytest.FixtureRequest) -> float | None:
    """No time derivative, or one Euler step."""
    return request.param


@pytest.fixture
def relaxed_solution() -> SolverProvider:
    """Tight PBiCGStab solvers with relaxation 0.7 on every scalar field."""
    names = "(T|G|k|epsilon|omega|nuTilda)"
    return SolverProvider(
        FvSolutionConfig.model_validate(
            {
                "solvers": {
                    names: {
                        "solver": "PBiCGStab",
                        "tolerance": 1e-14,
                        "relTol": 0,
                    }
                },
                "relaxationFactors": {"equations": {names: 0.7}},
            }
        )
    )


@pytest.fixture
def solution() -> SolverProvider:
    """Tight PBiCGStab solvers for every field of the small test cases."""
    solvers = {
        name: {"solver": "PBiCGStab", "tolerance": 1e-14, "relTol": 0}
        for name in ("U", "p", "T", "G", "k", "epsilon", "omega", "nuTilda")
    }
    return SolverProvider(FvSolutionConfig.model_validate({"solvers": solvers}))
