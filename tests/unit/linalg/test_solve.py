"""Solver selection, segregated field solves and solve gradients."""

from __future__ import annotations

from dataclasses import replace
from typing import final, override

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.gamg import GamgSolver
from gridfoam.linalg.interfaces import (
    ILinearSolver,
    IPreconditioner,
    IPreconditionerFactory,
)
from gridfoam.linalg.krylov import PBiCgSolver, PBiCgStabSolver, PcgSolver
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.preconditioner_factory import PreconditionerFactory
from gridfoam.linalg.pyamg import PyamgSolver
from gridfoam.linalg.smooth import SmoothSolver
from gridfoam.linalg.solve import make_solver, solve
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config.fvsolution import (
    FvSolutionConfig,
    KrylovConfig,
    SolverConfig,
    parse_solver_config,
)
from gridfoam.meta.enums import SolverGradMode

_CONTROLS = {"tolerance": 1e-12, "relTol": 0.0, "maxIter": 500}


def _matrix(
    grid: AxisProjectedGrid,
    *,
    skew: float = 0.0,
    shape: tuple[int, ...] = (),
) -> FvMatrix:
    """Diagonally dominant five-point operator on ``grid``."""
    internal = grid.internal
    opts = {"dtype": grid.dtype, "device": grid.device}
    ones = torch.ones(internal.num_single_faces, **opts)
    degree = (
        torch.zeros(grid.num_cells, **opts)
        .index_add(0, internal.owner_s, ones)
        .index_add(0, internal.neighbour_s, ones)
    )
    upper = torch.zeros(grid.num_internal_faces, **opts)
    lower = torch.zeros(grid.num_internal_faces, **opts)
    upper[internal.single_idx] = -1.0 - skew
    lower[internal.single_idx] = -1.0 + skew
    x, y = grid.cell_centers[:, 0], grid.cell_centers[:, 1]
    source = torch.sin(3.0 * x + 7.0 * y * y) + 0.5
    if shape:
        source = source[:, None] * torch.arange(1, shape[0] + 1, **opts)
    return FvMatrix(grid, degree + 2.0, upper, lower, source)


def _dense(system: LduSystem) -> Tensor:
    dense = torch.diag(system.diag)
    dense = dense.index_put(
        (system.upper_addr, system.lower_addr), system.lower, accumulate=True
    )
    return dense.index_put(
        (system.lower_addr, system.upper_addr), system.upper, accumulate=True
    )


def _entry(**entry: object) -> SolverConfig:
    return parse_solver_config({**_CONTROLS, **entry})


_SELECTIONS = [
    ({"solver": "PCG", "preconditioner": "DIC"}, PcgSolver),
    ({"solver": "PCG", "preconditioner": "GAMG"}, PcgSolver),
    ({"solver": "PBiCG", "preconditioner": "DILU"}, PBiCgSolver),
    ({"solver": "PBiCGStab", "preconditioner": "DILU"}, PBiCgStabSolver),
    ({"solver": "GAMG", "nCellsInCoarsestLevel": 4}, GamgSolver),
    ({"solver": "smoothSolver", "nSweeps": 2}, SmoothSolver),
    ({"solver": "PyAMG"}, PyamgSolver),
]


_ADJOINT = SolverGradMode.ADJOINT
_UNROLLED = SolverGradMode.UNROLLED
_GRADIENT_CASES = [
    (_ADJOINT, "PCG", "DIC", 0.0),
    (_ADJOINT, "PBiCGStab", "DILU", 0.3),
    (_ADJOINT, "GAMG", None, 0.3),
    (_UNROLLED, "PCG", "none", 0.0),
    (_UNROLLED, "PBiCG", "none", 0.3),
    (_UNROLLED, "PBiCGStab", "none", 0.3),
    pytest.param(
        _UNROLLED,
        "PBiCGStab",
        "DILU",
        0.3,
        marks=pytest.mark.xfail(
            strict=True,
            reason="the DIC/DILU sweep detaches the residual it is given, "
            "so the unrolled recurrence loses the preconditioned step",
        ),
    ),
]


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
    @pytest.mark.parametrize(("entry", "expected"), _SELECTIONS)
    def test_entry_selects_solver_class(
        self, entry: dict[str, object], expected: type[ILinearSolver]
    ) -> None:
        assert type(make_solver(_entry(**entry))) is expected

    @pytest.mark.parametrize(("entry", "_kind"), _SELECTIONS)
    def test_every_solver_matches_dense(
        self, entry: dict[str, object], _kind: type[ILinearSolver]
    ) -> None:
        matrix = _matrix(make_grid())
        psi, performance = solve(matrix, _entry(**entry))
        expected = torch.linalg.solve(
            _dense(LduSystem.from_matrix(matrix)), matrix.source
        )
        torch.testing.assert_close(psi, expected, rtol=1e-7, atol=1e-7)
        assert performance.converged

    def test_injected_preconditioner_factory_is_used(self) -> None:
        """``make_solver`` hands a Krylov solver the given factory."""
        built: list[LduSystem] = []

        @final
        class Recording(IPreconditionerFactory):
            @override
            def make(
                self, system: LduSystem, matrix: FvMatrix, config: KrylovConfig
            ) -> IPreconditioner:
                built.append(system)
                return PreconditionerFactory().make(system, matrix, config)

        matrix = _matrix(make_grid())
        config = _entry(solver="PCG", preconditioner="DIC")
        solver = make_solver(config, preconditioner_factory=Recording())
        psi, performance = solve(matrix, solver)
        assert built
        assert performance.converged
        torch.testing.assert_close(psi, solve(matrix, config)[0])

    def test_injected_solver_is_used(self) -> None:
        matrix = _matrix(make_grid(), skew=0.3)
        config = _entry(solver="PBiCGStab", preconditioner="DILU")
        injected = make_solver(config)
        by_object, _ = solve(matrix, injected)
        by_config, _ = solve(matrix, config)
        torch.testing.assert_close(by_object, by_config)

    @pytest.mark.parametrize("skew", [0.0, 0.3])
    def test_vector_field_is_segregated(self, skew: float) -> None:
        matrix = _matrix(make_grid(), skew=skew, shape=(3,))
        psi, performance = solve(
            matrix, _entry(solver="PBiCGStab", preconditioner="DILU")
        )
        assert psi.shape == matrix.source.shape
        assert performance.n_components == 3
        dense = _dense(LduSystem.from_matrix(matrix, (0,)))
        torch.testing.assert_close(
            psi, torch.linalg.solve(dense, matrix.source), rtol=1e-9, atol=1e-9
        )

    def test_component_boundary_diagonals(self) -> None:
        grid = make_grid()
        matrix = _matrix(grid, shape=(2,))
        coeffs = torch.tensor([[1.0, 5.0]], dtype=grid.dtype)
        matrix = matrix.with_internal_coeffs(torch.tensor([3]), coeffs)
        psi, _ = solve(matrix, _entry(solver="PCG", preconditioner="DIC"))
        for column in range(2):
            dense = _dense(LduSystem.from_matrix(matrix, (column,)))
            torch.testing.assert_close(
                psi[:, column],
                torch.linalg.solve(dense, matrix.source[:, column]),
            )

    def test_initial_guess_is_not_differentiated(self) -> None:
        matrix = _matrix(make_grid())
        guess = torch.ones_like(matrix.source).requires_grad_(True)
        psi, _ = solve(matrix, _entry(solver="PCG"), guess)
        assert not psi.requires_grad

    @pytest.mark.parametrize(
        ("mode", "kind", "preconditioner", "skew"), _GRADIENT_CASES
    )
    def test_solve_gradient_matches_dense(
        self,
        mode: SolverGradMode,
        kind: str,
        preconditioner: str | None,
        skew: float,
    ) -> None:
        """Adjoint gradients are exact up to the transposed solve.

        An unrolled gradient differentiates the truncated recurrence, which
        converges more slowly than the iterate, so it is compared at 1e-5.
        """
        base = _matrix(make_grid(), skew=skew)
        diag = base.diag.clone().requires_grad_(True)
        source = base.source.clone().requires_grad_(True)
        matrix = replace(base, diag=diag, source=source)
        weights = torch.cos(torch.arange(base.diag.shape[0], dtype=diag.dtype))
        entry: dict[str, object] = {"solver": kind}
        if preconditioner is not None:
            entry["preconditioner"] = preconditioner
        else:
            entry["nCellsInCoarsestLevel"] = 4
        psi, _ = solve(matrix, _entry(**entry), grad_mode=mode)
        (weights * psi).sum().backward()

        ref_diag = base.diag.clone().requires_grad_(True)
        ref_source = base.source.clone().requires_grad_(True)
        system = LduSystem.from_matrix(replace(base, diag=ref_diag))
        reference = torch.linalg.solve(_dense(system), ref_source)
        (weights * reference).sum().backward()
        atol = 1e-10 if mode is _ADJOINT else 1e-5
        for got, expected in ((diag, ref_diag), (source, ref_source)):
            assert got.grad is not None and expected.grad is not None
            torch.testing.assert_close(
                got.grad, expected.grad, rtol=1e-8, atol=atol
            )

    @pytest.mark.parametrize(
        ("name", "final", "expected"),
        [
            ("p", False, PcgSolver),
            ("p", True, GamgSolver),
            ("U", False, SmoothSolver),
            ("k", True, SmoothSolver),
        ],
    )
    def test_provider_looks_up_solver_by_name(
        self, name: str, final: bool, expected: type[ILinearSolver]
    ) -> None:
        provider = SolverProvider(_solution())
        assert type(provider.solver(name, final=final)) is expected

    def test_provider_passes_entry_to_injected_factory(self) -> None:
        seen: list[SolverConfig] = []
        solution = _solution()

        def factory(config: SolverConfig) -> ILinearSolver:
            seen.append(config)
            return make_solver(config)

        provider = SolverProvider(solution, factory=factory)
        provider.solver("p", final=True)
        assert seen == [solution.solvers["pFinal"]]

    def test_provider_passes_settings_through(self) -> None:
        provider = SolverProvider(_solution())
        assert provider.relaxation_factors.fields == {"p": 0.3}
        assert provider.adjust_phi is False


class TestErrorHandling:
    def test_guess_shape_must_match_source(self) -> None:
        matrix = _matrix(make_grid())
        guess = torch.zeros((matrix.source.shape[0], 3), dtype=torch.float64)
        with pytest.raises(ValueError, match="same shape"):
            solve(matrix, _entry(solver="PCG"), guess)

    @pytest.mark.parametrize(
        "entry",
        [
            {"solver": "GAMG"},
            {"solver": "smoothSolver"},
            {"solver": "PyAMG"},
        ],
    )
    def test_non_krylov_rejects_unrolled(
        self, entry: dict[str, object]
    ) -> None:
        with pytest.raises(RuntimeError, match="unrolling"):
            solve(
                _matrix(make_grid()),
                _entry(**entry),
                grad_mode=SolverGradMode.UNROLLED,
            )

    def test_missing_solver_entry(self) -> None:
        provider = SolverProvider(_solution())
        with pytest.raises(KeyError, match="T"):
            provider.solver("T")


def _solved(grid: AxisProjectedGrid) -> Tensor:
    psi, _ = solve(_matrix(grid), _entry(solver="PCG", preconditioner="DIC"))
    return psi


@pytest.mark.gpu
def test_solve_matches_cuda() -> None:
    """Converged PCG on both devices; compare at 1e-9."""
    assert_matches_cuda(_solved, make_grid(), rtol=1e-9, atol=1e-9)
