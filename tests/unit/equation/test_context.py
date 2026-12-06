"""Time history, time levels and the case-wide ``SolverContext``."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.fields import linear_scalar_field
from tests.helpers.grids import make_grid

from gridfoam.equation.context import SolverContext, TimeHistory, TimeLevel
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import FvSchemesConfig, FvSolutionConfig
from gridfoam.meta.field_names import TEMPERATURE, VELOCITY


def _scheme(ddt: str = "Euler") -> FvDiscretization:
    return FvDiscretization(
        FvSchemesConfig.model_validate(
            {
                "ddtSchemes": {"default": ddt},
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
    def test_history_with_memories_returns_new_read_only_history(self) -> None:
        start = TimeHistory.fresh((VELOCITY,))
        assert set(start.memories) == {VELOCITY}
        assert start.ddt_corr is None
        memory = CrankNicolsonMemory()
        updated = start.with_memories({TEMPERATURE: memory})
        assert updated.memories[TEMPERATURE] is memory
        assert updated.memories[VELOCITY] is start.memories[VELOCITY]
        assert TEMPERATURE not in start.memories
        with pytest.raises(TypeError):
            start.memories[VELOCITY] = memory  # type: ignore[index]

    def test_history_advances_only_crank_nicolson_unknowns(self) -> None:
        grid = make_grid()
        field = linear_scalar_field(grid).with_name(TEMPERATURE)
        archived = field.store_old_time(0.1, levels=2)
        start = TimeHistory.fresh((TEMPERATURE,))
        euler = _scheme().ddt_scheme(TEMPERATURE)
        assert start.advance(archived, euler) is start
        cn = _scheme("CrankNicolson 0.9").ddt_scheme(TEMPERATURE)
        advanced = start.advance(archived, cn)
        assert advanced.memories[TEMPERATURE].steps == 1
        assert start.memories[TEMPERATURE].steps == 0
        with pytest.raises(ValueError, match="already advanced"):
            advanced.advance(archived, cn)

    def test_time_level_defaults_to_steady(self) -> None:
        time = TimeLevel()
        assert time.dt is None
        assert time.r_delta_t is None
        assert dict(time.history.memories) == {}

    def test_time_level_ddt_reads_history_of_unknown(self) -> None:
        grid = make_grid()
        field = linear_scalar_field(grid).with_name(TEMPERATURE)
        archived = field.store_old_time(0.1, levels=2)
        steady = TimeLevel().ddt(_scheme().fvm, archived)
        torch.testing.assert_close(steady.diag, torch.zeros_like(steady.diag))
        euler = TimeLevel(0.1).ddt(_scheme().fvm, archived)
        torch.testing.assert_close(euler.diag, grid.cell_volumes / 0.1)
        scheme = _scheme("CrankNicolson 0.9")
        with pytest.raises(ValueError, match="history of its unknown"):
            TimeLevel(0.1).ddt(scheme.fvm, archived)
        memories = {TEMPERATURE: CrankNicolsonMemory().advance(archived, 0.9)}
        cn = TimeLevel(0.1, history=TimeHistory(memories)).ddt(
            scheme.fvm, archived
        )
        torch.testing.assert_close(cn.diag, euler.diag)

    def test_solver_context_operators_default_empty_and_read_only(self) -> None:
        context = SolverContext(_scheme(), _solution())
        assert dict(context.operators) == {}
        with pytest.raises(TypeError):
            context.operators[("momentum", "ddt(U)")] = 0.0  # type: ignore[index]
