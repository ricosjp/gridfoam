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


@pytest.fixture
def solution() -> SolverProvider:
    """Tight PBiCGStab solvers for every field of the small test cases."""
    solvers = {
        name: {"solver": "PBiCGStab", "tolerance": 1e-14, "relTol": 0}
        for name in ("U", "p", "T", "G", "k", "epsilon", "omega", "nuTilda")
    }
    return SolverProvider(FvSolutionConfig.model_validate({"solvers": solvers}))
