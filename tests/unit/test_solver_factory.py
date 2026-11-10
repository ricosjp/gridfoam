"""``make_solver`` maps each ``fvSolution`` entry onto its solver class.

PCG is the symmetric Krylov method. There is no ``CG`` or ``BiCGSTAB``
member. The default residual norm is ``L_1``. An unknown solver name
fails while the entry is parsed.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from gridfoam.linalg.gamg import GamgSolver
from gridfoam.linalg.krylov import PBiCgSolver, PBiCgStabSolver, PcgSolver
from gridfoam.linalg.pyamg import PyamgSolver
from gridfoam.linalg.smooth import SmoothSolver
from gridfoam.linalg.solve import make_solver
from gridfoam.meta.config import (
    GamgSolverConfig,
    KrylovGamgConfig,
    KrylovSolverConfig,
    PyamgSolverConfig,
    SmoothSolverConfig,
    parse_solver_config,
)
from gridfoam.meta.enums import NormType, SolverType


def test_krylov_entries_build_their_solvers() -> None:
    """PCG, PBiCG and PBiCGStab each build the matching Krylov solver."""
    pcg = make_solver(KrylovSolverConfig(solver=SolverType.PCG))
    pbicg = make_solver(KrylovSolverConfig(solver=SolverType.PBICG))
    stab = make_solver(KrylovSolverConfig(solver=SolverType.PBICG_STAB))
    assert isinstance(pcg, PcgSolver)
    assert isinstance(pbicg, PBiCgSolver)
    assert isinstance(stab, PBiCgStabSolver)
    assert pcg.config.norm_type is NormType.L_1


def test_gamg_preconditioned_krylov_stays_a_krylov_solver() -> None:
    """``preconditioner GAMG`` still constructs PCG, not the GAMG solver."""
    config = KrylovGamgConfig(solver=SolverType.PCG)
    assert isinstance(make_solver(config), PcgSolver)


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (GamgSolverConfig(), GamgSolver),
        (SmoothSolverConfig(), SmoothSolver),
        (PyamgSolverConfig(), PyamgSolver),
    ],
)
def test_standalone_entries_build_their_solvers(
    config: GamgSolverConfig | SmoothSolverConfig | PyamgSolverConfig,
    expected: type,
) -> None:
    """GAMG, smoothSolver and PyAMG build those solver classes."""
    assert isinstance(make_solver(config), expected)


def test_unknown_solver_name_is_rejected_at_parse() -> None:
    """Names outside ``SolverType``, including the old CG spelling, fail."""
    with pytest.raises(ValidationError):
        parse_solver_config({"solver": "CG"})
    with pytest.raises(ValidationError):
        parse_solver_config({"solver": "not_a_solver"})
