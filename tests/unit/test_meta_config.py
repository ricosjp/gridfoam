"""
Configuration parses OpenFOAM scheme lines and retains solver and
diagnostic defaults.
"""

from __future__ import annotations

from gridfoam.meta.config import (
    ContinuityErrorConfig,
    FvSchemesConfig,
    FvSolutionConfig,
    KrylovSolverConfig,
    PostProcessingConfig,
    ResidualControlEntry,
    SIMPLEAlgorithm,
    SolverInfoConfig,
)
from gridfoam.meta.enums import (
    GradScheme,
    NormType,
    PreconditionerType,
    SolverType,
)


def test_fvschemes_regularizes_div_scheme_keys() -> None:
    """Extra whitespace around div-scheme keys is stripped on validation."""
    cfg = FvSchemesConfig.model_validate(
        {"divSchemes": {"default  ,  linear": "Gauss linear"}}
    )
    assert "default, linear" in cfg.div_schemes
    assert str(cfg.div_schemes["default, linear"]) == "Gauss linear"


def test_fvschemes_accepts_grad_scheme_values() -> None:
    """Grad-scheme lines coerce to Gauss linear and leastSquares."""
    cfg = FvSchemesConfig.model_validate(
        {
            "gradSchemes": {
                "default": "Gauss linear",
                "grad(p)": "leastSquares",
            }
        }
    )
    parsed = cfg.parsed_grad
    assert parsed["default"] is not None
    assert parsed["default"].scheme is GradScheme.GAUSS_LINEAR
    assert parsed["grad(p)"] is not None
    assert parsed["grad(p)"].scheme is GradScheme.LEAST_SQUARES


def test_solver_config_defaults() -> None:
    """
    Krylov defaults are no preconditioner, tolerance 1e-6, 1000 iterations,
    and the OpenFOAM L1 residual norm.
    """
    sc = KrylovSolverConfig(solver=SolverType.PCG)
    assert sc.preconditioner is PreconditionerType.NONE
    assert sc.tolerance == 1e-6
    assert sc.max_iter == 1000
    assert sc.norm_type is NormType.L_1


def test_residual_control_entry_and_adjust_phi_defaults() -> None:
    """
    A bare residual-control number is an absolute tolerance, and flux
    adjustment defaults to enabled.
    """
    entry = ResidualControlEntry(tolerance=1e-6, relTol=0.01)
    assert entry.tolerance == 1e-6
    assert entry.rel_tol == 0.01

    algo = SIMPLEAlgorithm.model_validate(
        {
            "residualControl": {
                "p": 1e-8,
                "U": {"tolerance": 1e-6, "relTol": 0.1},
            },
            "consistent": True,
        }
    )
    assert algo.consistent is True
    assert algo.residual_control["p"].tolerance == 1e-8
    assert algo.residual_control["U"].rel_tol == 0.1

    fv = FvSolutionConfig(
        solvers={"p": KrylovSolverConfig(solver=SolverType.PCG)},
        SIMPLE=algo,
    )
    assert fv.adjust_phi is True


def test_post_processing_diagnostics_config_parses() -> None:
    """Diagnostics retain requested solver fields and the output interval."""
    cfg = PostProcessingConfig(
        continuityError=ContinuityErrorConfig(),
        solverInfo=SolverInfoConfig(fields=["U", "p"], writeInterval=2),
    )
    assert cfg.continuity_error is not None
    assert cfg.continuity_error.write_interval == 1
    assert cfg.solver_info is not None
    assert cfg.solver_info.fields == ["U", "p"]
    assert cfg.solver_info.write_interval == 2
