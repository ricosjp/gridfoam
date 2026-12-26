"""Linear-solver variants, residuals and algorithm selection."""

from __future__ import annotations

import pytest

from gridfoam.meta.config.fvsolution import (
    FvSolutionConfig,
    GamgSolverConfig,
    KrylovGamgConfig,
    KrylovSolverConfig,
    PIMPLEAlgorithm,
    PISOAlgorithm,
    PotentialFlowConfig,
    PyamgSolverConfig,
    SIMPLEAlgorithm,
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

    @pytest.mark.parametrize(
        "controls",
        [SIMPLEAlgorithm, PISOAlgorithm, PIMPLEAlgorithm, PotentialFlowConfig],
    )
    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
    def test_nonfinite_reference_values(
        self, controls: type, bad: float
    ) -> None:
        with pytest.raises(ValueError, match="finite"):
            controls(pRefValue=bad)
        if controls is PotentialFlowConfig:
            with pytest.raises(ValueError, match="finite"):
                controls(PhiRefValue=bad)

    @pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
    def test_invalid_absolute_flux_tolerance(self, bad: float) -> None:
        with pytest.raises(ValueError, match="absoluteFluxTolerance"):
            SIMPLEAlgorithm.model_validate({"absoluteFluxTolerance": bad})

    @pytest.mark.parametrize(
        ("entry", "match"),
        [
            pytest.param({}, "unsupported solver", id="missing"),
            pytest.param({"solver": "foo"}, "expected tags", id="unknown"),
        ],
    )
    def test_rejects_missing_or_unknown_solver(
        self, entry: dict[str, object], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            parse_solver_config(entry)

    def test_rejects_pbicg_with_gamg_preconditioner(self) -> None:
        """PBiCG needs the transpose of the preconditioner, not a V-cycle."""
        with pytest.raises(ValueError):
            parse_solver_config({"solver": "PBiCG", "preconditioner": "GAMG"})

    def test_rejects_smoother_omega_above_one(self) -> None:
        with pytest.raises(ValueError, match="less than or equal to 1"):
            parse_solver_config({"solver": "smoothSolver", "omega": 1.5})

    def test_rejects_smooth_solver_without_sweeps(self) -> None:
        with pytest.raises(ValueError, match="greater than or equal to 1"):
            parse_solver_config({"solver": "smoothSolver", "nSweeps": 0})

    def test_rejects_two_coupling_algorithms(self) -> None:
        with pytest.raises(ValueError, match="only one of"):
            FvSolutionConfig.model_validate(
                {
                    "solvers": {"p": {"solver": "PCG"}},
                    "SIMPLE": {},
                    "PISO": {},
                }
            )

    def test_rejects_transonic_pimple(self) -> None:
        with pytest.raises(
            ValueError, match="transonic PIMPLE is not supported"
        ):
            PIMPLEAlgorithm.model_validate({"transonic": True})

    def test_rejects_negative_reference_cell(self) -> None:
        with pytest.raises(ValueError, match="greater than or equal to 0"):
            FvSolutionConfig.model_validate(
                {
                    "solvers": {"p": {"solver": "PCG"}},
                    "SIMPLE": {"pRefCell": -1},
                }
            )

    @pytest.mark.parametrize(
        "value", [float("nan"), float("inf"), -float("inf")]
    )
    @pytest.mark.parametrize("key", ["tolerance", "relTol"])
    def test_non_finite_solver_and_residual_controls(
        self, value: float, key: str
    ) -> None:
        with pytest.raises(ValueError, match="finite number"):
            parse_solver_config({"solver": "PCG", key: value})
        with pytest.raises(ValueError, match="finite number"):
            FvSolutionConfig.model_validate(
                {
                    "solvers": {},
                    "SIMPLE": {
                        "residualControl": {"p": {"tolerance": 0.1, key: value}}
                    },
                }
            )

    @pytest.mark.parametrize(
        "settings",
        [
            {"relaxationFactors": {"fields": {"p": float("inf")}}},
            {"relaxationFactors": {"equations": {"U": float("nan")}}},
            {"SIMPLE": {"residualControl": {"p": float("inf")}}},
            {"PIMPLE": {"pRefValue": float("-inf")}},
            {"potentialFlow": {"PhiRefValue": float("nan")}},
        ],
    )
    def test_non_finite_factors_and_references(
        self, settings: dict[str, object]
    ) -> None:
        with pytest.raises(ValueError, match="finite number"):
            FvSolutionConfig.model_validate({"solvers": {}, **settings})

    def test_rejects_boolean_residual(self) -> None:
        with pytest.raises(ValueError):
            FvSolutionConfig.model_validate(
                {
                    "solvers": {"p": {"solver": "PCG"}},
                    "SIMPLE": {"residualControl": {"p": True}},
                }
            )

    def test_missing_solver_key_raises_key_error(self) -> None:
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

    def test_krylov_config_round_trips_through_parser(self) -> None:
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

    def test_smooth_solver_keeps_sweeps_and_omega(self) -> None:
        parsed = parse_solver_config(
            {"solver": "smoothSolver", "nSweeps": 2, "omega": 0.75}
        )
        assert isinstance(parsed, SmoothSolverConfig)
        assert parsed.n_sweeps == 2
        assert parsed.omega == pytest.approx(0.75)

    def test_pyamg_keeps_norm_and_iteration_limits(self) -> None:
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

    def test_residual_accepts_number_or_mapping(self) -> None:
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

    def test_non_transonic_pimple_keeps_correctors(self) -> None:
        config = PIMPLEAlgorithm.model_validate(
            {"transonic": False, "nCorrectors": 2, "nOuterCorrectors": 3}
        )
        assert config.transonic is False
        assert config.n_correctors == 2
        assert config.n_outer_correctors == 3

    def test_solver_lookup_prefers_exact_key_over_pattern(self) -> None:
        config = FvSolutionConfig.model_validate(
            {
                "solvers": {
                    "U": {"solver": "PCG", "tolerance": 1.0e-2},
                    "U.*": {"solver": "PBiCGStab", "tolerance": 1.0e-8},
                }
            }
        )
        assert config.solver("U").tolerance == pytest.approx(1.0e-2)
        assert config.solver("Ux").tolerance == pytest.approx(1.0e-8)

    def test_final_lookup_prefers_final_entry_over_plain(self) -> None:
        """``final`` tries ``<name>Final`` before the plain name."""
        config = FvSolutionConfig.model_validate(
            {
                "solvers": {
                    "pFinal": {
                        "solver": "GAMG",
                        "tolerance": 1.0e-12,
                        "nVcycles": 1,
                    },
                    "p": {"solver": "PCG", "tolerance": 1.0e-4},
                }
            }
        )
        final = config.solver("p", final=True)
        assert isinstance(final, GamgSolverConfig)
        assert final.tolerance == pytest.approx(1.0e-12)
        assert final.gamg.n_v_cycles == 1
        assert config.solver("p").tolerance == pytest.approx(1.0e-4)

    def test_final_lookup_falls_back_to_plain_name(self) -> None:
        plain = FvSolutionConfig.model_validate(
            {"solvers": {"p": {"solver": "PCG", "tolerance": 1.0e-3}}}
        )
        assert plain.solver("p", final=True).tolerance == pytest.approx(1.0e-3)


@pytest.mark.parametrize(
    ("settings", "hint"),
    [
        ({"PIMPLE": {"nOuterCorrector": 3}}, "nOuterCorrectors"),
        ({"PISO": {"nCorrector": 2}}, "nCorrector"),
        ({"SIMPLE": {"momentumPredictr": False}}, "momentumPredictr"),
        ({"solvers": {"p": {"solver": "PCG", "relToll": 0.1}}}, "relToll"),
        ({"relaxationFactors": {"equation": {"U": 0.2}}}, "equation"),
    ],
)
def test_unknown_numerical_options(
    settings: dict[str, object], hint: str
) -> None:
    with pytest.raises(ValueError, match=hint):
        FvSolutionConfig.model_validate({"solvers": {}, **settings})
