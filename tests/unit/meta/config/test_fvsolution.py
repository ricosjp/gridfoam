"""Linear-solver variants, residuals and algorithm selection."""

from __future__ import annotations

import pytest

from gridfoam.meta.config.fvsolution import (
    FvSolutionConfig,
    GamgSolverConfig,
    KrylovGamgConfig,
    KrylovSolverConfig,
    PIMPLEAlgorithm,
    PyamgSolverConfig,
    SmoothSolverConfig,
    parse_solver_config,
)
from gridfoam.meta.enums import (
    NormType,
    PreconditionerType,
    SolverType,
)


class TestErrorHandling:
    """Unsupported solvers and more than one coupling algorithm."""

    def test_unknown_solver(self) -> None:
        with pytest.raises(ValueError, match="unsupported solver"):
            parse_solver_config({})
        with pytest.raises(ValueError):
            parse_solver_config({"solver": "foo"})

    def test_pbicg_cannot_precondition_with_gamg(self) -> None:
        """PBiCG needs the transpose of the preconditioner, not a V-cycle."""
        with pytest.raises(ValueError):
            parse_solver_config({"solver": "PBiCG", "preconditioner": "GAMG"})

    def test_omega_above_one(self) -> None:
        with pytest.raises(ValueError, match="less than or equal to 1"):
            parse_solver_config({"solver": "smoothSolver", "omega": 1.5})

    def test_smooth_solver_needs_a_sweep(self) -> None:
        with pytest.raises(ValueError, match="greater than or equal to 1"):
            parse_solver_config({"solver": "smoothSolver", "nSweeps": 0})

    def test_two_algorithms(self) -> None:
        with pytest.raises(ValueError, match="only one of"):
            FvSolutionConfig.model_validate(
                {
                    "solvers": {"p": {"solver": "PCG"}},
                    "SIMPLE": {},
                    "PISO": {},
                }
            )

    def test_transonic_pimple(self) -> None:
        with pytest.raises(
            ValueError, match="transonic PIMPLE is not supported"
        ):
            PIMPLEAlgorithm.model_validate({"transonic": True})

    def test_negative_reference_cell(self) -> None:
        with pytest.raises(ValueError, match="greater than or equal to 0"):
            FvSolutionConfig.model_validate(
                {
                    "solvers": {"p": {"solver": "PCG"}},
                    "SIMPLE": {"pRefCell": -1},
                }
            )

    def test_boolean_is_not_a_residual(self) -> None:
        with pytest.raises(ValueError):
            FvSolutionConfig.model_validate(
                {
                    "solvers": {"p": {"solver": "PCG"}},
                    "SIMPLE": {"residualControl": {"p": True}},
                }
            )

    def test_missing_solver_name(self) -> None:
        config = FvSolutionConfig.model_validate(
            {"solvers": {"U": {"solver": "PCG"}}}
        )
        with pytest.raises(KeyError, match="pFinal"):
            config.solver("p", final=True)
        with pytest.raises(KeyError, match="'p'"):
            config.solver("p")


class TestNumerics:
    """Parsed tolerances, nested GAMG controls and solver lookup."""

    @pytest.mark.parametrize(
        ("key", "steady"),
        [("SIMPLE", True), ("PISO", False), ("PIMPLE", False)],
    )
    def test_selected_algorithm_decides_steadiness(
        self, key: str, steady: bool
    ) -> None:
        config = FvSolutionConfig.model_validate({"solvers": {}, key: {}})
        assert config.algorithm is getattr(config, key)
        assert config.steady is steady

    def test_no_algorithm_is_not_steady(self) -> None:
        config = FvSolutionConfig.model_validate({"solvers": {}})
        assert config.algorithm is None
        assert not config.steady

    def test_krylov_defaults_and_round_trip(self) -> None:
        parsed = parse_solver_config(
            {"solver": "PBiCG", "tolerance": 1.0e-4, "preconditioner": "DILU"}
        )
        assert isinstance(parsed, KrylovSolverConfig)
        assert parsed.solver is SolverType.PBICG
        assert parsed.preconditioner is PreconditionerType.DILU
        assert parsed.tolerance == pytest.approx(1.0e-4)
        again = parse_solver_config(parsed)
        assert isinstance(again, KrylovSolverConfig)
        assert again.tolerance == pytest.approx(1.0e-4)
        assert again.preconditioner is PreconditionerType.DILU

    def test_flat_gamg_keys_are_nested(self) -> None:
        parsed = parse_solver_config(
            {
                "solver": "GAMG",
                "tolerance": 1.0e-8,
                "nVcycles": 3,
                "omega": 0.5,
                "agglomerator": "algebraicPair",
            }
        )
        assert isinstance(parsed, GamgSolverConfig)
        assert parsed.tolerance == pytest.approx(1.0e-8)
        assert parsed.gamg.n_v_cycles == 3
        assert parsed.gamg.omega == pytest.approx(0.5)
        assert parsed.gamg.agglomerator.value == "algebraicPair"

    def test_krylov_gamg_keeps_unspecified_cycle_defaults(self) -> None:
        parsed = parse_solver_config(
            {"solver": "PCG", "preconditioner": "GAMG", "nPreSweeps": 1}
        )
        assert isinstance(parsed, KrylovGamgConfig)
        assert parsed.gamg.n_pre_sweeps == 1
        assert parsed.gamg.n_v_cycles == 2
        assert parsed.gamg.omega == pytest.approx(2.0 / 3.0)

    def test_smooth_solver_sweeps(self) -> None:
        parsed = parse_solver_config(
            {"solver": "smoothSolver", "nSweeps": 2, "omega": 0.75}
        )
        assert isinstance(parsed, SmoothSolverConfig)
        assert parsed.n_sweeps == 2
        assert parsed.omega == pytest.approx(0.75)

    def test_pyamg_norm(self) -> None:
        parsed = parse_solver_config(
            {
                "solver": "PyAMG",
                "tolerance": 1.0e-8,
                "relTol": 0.25,
                "normType": "l_2",
                "minIter": 1,
                "maxIter": 4,
            }
        )
        assert isinstance(parsed, PyamgSolverConfig)
        assert parsed.norm_type is NormType.L_2
        assert parsed.rel_tol == pytest.approx(0.25)
        assert parsed.min_iter == 1
        assert parsed.max_iter == 4

    def test_residual_number_and_mapping(self) -> None:
        config = FvSolutionConfig.model_validate(
            {
                "solvers": {"p": {"solver": "PCG"}},
                "SIMPLE": {
                    "residualControl": {
                        "p": 1.0e-4,
                        "U": {"tolerance": 1.0e-5, "relTol": 0.25},
                    },
                    "pRefCell": 3,
                    "pRefValue": 0.0,
                },
                "adjustPhi": False,
            }
        )
        assert config.SIMPLE is not None
        pressure = config.SIMPLE.residual_control["p"]
        velocity = config.SIMPLE.residual_control["U"]
        assert pressure.tolerance == pytest.approx(1.0e-4)
        assert pressure.rel_tol == pytest.approx(0.0)
        assert velocity.tolerance == pytest.approx(1.0e-5)
        assert velocity.rel_tol == pytest.approx(0.25)
        assert config.SIMPLE.p_ref_cell == 3
        assert config.adjust_phi is False

    def test_transonic_false_is_kept(self) -> None:
        config = PIMPLEAlgorithm.model_validate(
            {"transonic": False, "nCorrectors": 2, "nOuterCorrectors": 3}
        )
        assert config.transonic is False
        assert config.n_correctors == 2
        assert config.n_outer_correctors == 3

    def test_solver_lookup_prefers_exact_then_final(self) -> None:
        """``final`` tries ``<name>Final`` and then the plain name."""
        config = FvSolutionConfig.model_validate(
            {
                "solvers": {
                    "U": {"solver": "PCG", "tolerance": 1.0e-2},
                    "U.*": {"solver": "PBiCGStab", "tolerance": 1.0e-8},
                    "pFinal": {
                        "solver": "GAMG",
                        "tolerance": 1.0e-12,
                        "nVcycles": 1,
                    },
                    "p": {"solver": "PCG", "tolerance": 1.0e-4},
                }
            }
        )
        assert config.solver("U").tolerance == pytest.approx(1.0e-2)
        assert config.solver("Ux").tolerance == pytest.approx(1.0e-8)
        final = config.solver("p", final=True)
        assert isinstance(final, GamgSolverConfig)
        assert final.tolerance == pytest.approx(1.0e-12)
        assert final.gamg.n_v_cycles == 1
        assert config.solver("p").tolerance == pytest.approx(1.0e-4)

        plain = FvSolutionConfig.model_validate(
            {"solvers": {"p": {"solver": "PCG", "tolerance": 1.0e-3}}}
        )
        assert plain.solver("p", final=True).tolerance == pytest.approx(1.0e-3)
