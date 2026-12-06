"""fvSolution field-name lookup and settings exposed by ``SolverProvider``."""

from __future__ import annotations

import pytest

from gridfoam.linalg.gamg import GamgSolver
from gridfoam.linalg.interfaces import ILinearSolver
from gridfoam.linalg.krylov import PcgSolver
from gridfoam.linalg.smooth import SmoothSolver
from gridfoam.linalg.solve import make_solver
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config.fvsolution import FvSolutionConfig, SolverConfig


def _solution() -> FvSolutionConfig:
    return FvSolutionConfig.model_validate(
        {
            "solvers": {
                "p": {"solver": "PCG", "preconditioner": "DIC"},
                "pFinal": {"solver": "GAMG"},
                "(U|k)": {"solver": "smoothSolver"},
            },
            "relaxationFactors": {"fields": {"p": 0.3}},
            "adjustPhi": False,
        }
    )


class TestNumerics:
    @pytest.mark.parametrize(
        ("name", "final", "expected"),
        [
            ("p", False, PcgSolver),
            ("p", True, GamgSolver),
            ("U", False, SmoothSolver),
            ("k", True, SmoothSolver),
        ],
    )
    def test_field_name_and_final_flag_select_solver(
        self, name: str, final: bool, expected: type[ILinearSolver]
    ) -> None:
        """``k`` has no ``kFinal`` entry, so the final solve reuses ``k``."""
        provider = SolverProvider(_solution())
        assert type(provider.solver(name, final=final)) is expected

    def test_injected_factory_receives_selected_entry(self) -> None:
        seen: list[SolverConfig] = []
        solution = _solution()

        def factory(config: SolverConfig) -> ILinearSolver:
            seen.append(config)
            return make_solver(config)

        provider = SolverProvider(solution, factory=factory)
        provider.solver("p", final=True)
        assert seen == [solution.solvers["pFinal"]]

    def test_relaxation_and_adjust_phi_come_from_config(self) -> None:
        provider = SolverProvider(_solution())
        assert provider.relaxation_factors.fields == {"p": 0.3}
        assert provider.adjust_phi is False


class TestErrorHandling:
    def test_missing_solver_entry_raises_key_error(self) -> None:
        provider = SolverProvider(_solution())
        with pytest.raises(KeyError, match="T"):
            provider.solver("T")
