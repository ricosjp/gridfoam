"""Final solver lookup tries ``<name>Final`` and then the field name.

``FvSolutionConfig.solver`` and ``SolverProvider.solver`` share that
order. A missing field raises ``KeyError``. There is no separate
resolver module and no ``p_final`` key.
"""

from __future__ import annotations

import pytest

from gridfoam.linalg.krylov import PBiCgStabSolver, PcgSolver
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import FvSolutionConfig
from gridfoam.meta.enums import PreconditionerType, SolverType


def _solution(solvers: dict[str, dict[str, object]]) -> FvSolutionConfig:
    """Parse a solvers dictionary with no pressure-velocity algorithm.

    Parameters
    ----------
    solvers : dict
        Raw ``fvSolution`` solver entries.

    Returns
    -------
    FvSolutionConfig
        Configuration whose only contents are ``solvers``.
    """
    return FvSolutionConfig.model_validate({"solvers": solvers})


def test_final_lookup_prefers_the_final_key() -> None:
    """The last corrector reads ``pFinal`` when that entry exists."""
    config = _solution(
        {
            "p": {
                "solver": SolverType.PCG,
                "preconditioner": PreconditionerType.NONE,
                "tolerance": 1e-6,
            },
            "pFinal": {
                "solver": SolverType.PCG,
                "preconditioner": PreconditionerType.DIC,
                "tolerance": 1e-8,
            },
        }
    )
    final = config.solver("p", final=True)
    primary = config.solver("p", final=False)
    assert final.tolerance == pytest.approx(1e-8)
    assert final.preconditioner is PreconditionerType.DIC
    assert primary.tolerance == pytest.approx(1e-6)

    provider = SolverProvider(config)
    assert isinstance(provider.solver("p", final=True), PcgSolver)
    assert provider.solver("p", final=True).config.tolerance == pytest.approx(
        1e-8
    )
    assert provider.solver("p").config is primary


def test_final_lookup_falls_back_to_the_field_name() -> None:
    """Without ``pFinal``, the final iteration uses the ``p`` entry."""
    config = _solution(
        {
            "p": {
                "solver": SolverType.PBICG_STAB,
                "preconditioner": PreconditionerType.DIAGONAL,
            }
        }
    )
    found = config.solver("p", final=True)
    assert found.solver is SolverType.PBICG_STAB
    built = SolverProvider(config).solver("p", final=True)
    assert isinstance(built, PBiCgStabSolver)


def test_missing_solver_name_raises_key_error() -> None:
    """A field with no entry and no matching pattern raises ``KeyError``."""
    config = _solution(
        {
            "p": {
                "solver": SolverType.PCG,
                "preconditioner": PreconditionerType.NONE,
            }
        }
    )
    with pytest.raises(KeyError, match="missing"):
        config.solver("missing")
