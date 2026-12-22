"""Solver construction from config, segregated field solves and gradients."""

from __future__ import annotations

from dataclasses import replace
from typing import final, override

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from tests.helpers.matrices import dense_ldu, five_point_matrix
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
from gridfoam.meta.config.fvsolution import (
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
    """Five-point operator with a source that varies in x and y."""
    x, y = grid.cell_centers[:, 0], grid.cell_centers[:, 1]
    source = torch.sin(3.0 * x + 7.0 * y * y) + 0.5
    return five_point_matrix(grid, skew=skew, source=source, shape=shape)


def _entry(**entry: object) -> SolverConfig:
    return parse_solver_config({**_CONTROLS, **entry})


def _diagonal_two_cell(
    a: Tensor, *, second: float = 2.0, source: Tensor | None = None
) -> FvMatrix:
    """Two-cell diagonal system ``diag(a, second) psi = source``."""
    grid = make_grid(resolution=(2, 1, 1))
    diag = torch.stack((a, a.new_tensor(second)))
    zeros = torch.zeros(grid.num_internal_faces, dtype=a.dtype)
    rhs = torch.ones(2, dtype=a.dtype) if source is None else source
    return FvMatrix(grid, diag, zeros, zeros, rhs)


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
    (_UNROLLED, "PCG", "DIC", 0.0),
    (_UNROLLED, "PBiCGStab", "DILU", 0.3),
]


class TestNumerics:
    @pytest.mark.parametrize(("entry", "expected"), _SELECTIONS)
    def test_config_entry_selects_solver_class(
        self, entry: dict[str, object], expected: type[ILinearSolver]
    ) -> None:
        assert type(make_solver(_entry(**entry))) is expected

    @pytest.mark.parametrize(("entry", "_kind"), _SELECTIONS)
    def test_config_entry_solve_matches_dense(
        self, entry: dict[str, object], _kind: type[ILinearSolver]
    ) -> None:
        """Controls reach the built solver; per-solver cases live elsewhere."""
        matrix = _matrix(make_grid())
        psi, performance = solve(matrix, _entry(**entry))
        expected = torch.linalg.solve(
            dense_ldu(LduSystem.from_matrix(matrix)), matrix.source
        )
        torch.testing.assert_close(psi, expected, rtol=1e-7, atol=1e-7)
        assert performance.converged

    def test_make_solver_uses_injected_preconditioner_factory(self) -> None:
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

    def test_solver_object_matches_solve_by_config(self) -> None:
        matrix = _matrix(make_grid(), skew=0.3)
        config = _entry(solver="PBiCGStab", preconditioner="DILU")
        injected = make_solver(config)
        by_object, _ = solve(matrix, injected)
        by_config, _ = solve(matrix, config)
        torch.testing.assert_close(by_object, by_config)

    @pytest.mark.parametrize("skew", [0.0, 0.3])
    def test_vector_field_components_match_dense(self, skew: float) -> None:
        matrix = _matrix(make_grid(), skew=skew, shape=(3,))
        psi, performance = solve(
            matrix, _entry(solver="PBiCGStab", preconditioner="DILU")
        )
        assert psi.shape == matrix.source.shape
        assert performance.n_components == 3
        dense = dense_ldu(LduSystem.from_matrix(matrix, (0,)))
        torch.testing.assert_close(
            psi, torch.linalg.solve(dense, matrix.source), rtol=1e-9, atol=1e-9
        )

    def test_vector_solve_uses_each_component_internal_coeffs(self) -> None:
        grid = make_grid()
        matrix = _matrix(grid, shape=(2,))
        coeffs = torch.tensor([[1.0, 5.0]], dtype=grid.dtype)
        matrix = matrix.with_internal_coeffs(torch.tensor([3]), coeffs)
        psi, _ = solve(matrix, _entry(solver="PCG", preconditioner="DIC"))
        for column in range(2):
            dense = dense_ldu(LduSystem.from_matrix(matrix, (column,)))
            torch.testing.assert_close(
                psi[:, column],
                torch.linalg.solve(dense, matrix.source[:, column]),
            )

    def test_initial_guess_gradient_is_not_tracked(self) -> None:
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
        reference = torch.linalg.solve(dense_ldu(system), ref_source)
        (weights * reference).sum().backward()
        atol = 1e-10 if mode is _ADJOINT else 1e-5
        for got, expected in ((diag, ref_diag), (source, ref_source)):
            assert got.grad is not None and expected.grad is not None
            torch.testing.assert_close(
                got.grad, expected.grad, rtol=1e-8, atol=atol
            )

    def test_converged_adjoint_and_truncated_unrolled_on_diagonal_system(
        self,
    ) -> None:
        """``A = diag(a, 2)``, ``b = (1, 1)``: exact vs 1-step unrolled."""
        a_exact = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        psi_exact, perf_exact = solve(
            _diagonal_two_cell(a_exact),
            _entry(solver="PCG", preconditioner="none", maxIter=2),
            grad_mode=_ADJOINT,
        )
        assert perf_exact.converged
        assert psi_exact[0].item() == pytest.approx(1.0)
        psi_exact[0].backward()
        assert a_exact.grad is not None
        assert a_exact.grad.item() == pytest.approx(-1.0)

        a_unrolled = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        psi_unrolled, perf_unrolled = solve(
            _diagonal_two_cell(a_unrolled),
            _entry(solver="PCG", preconditioner="none", maxIter=1),
            grad_mode=_UNROLLED,
        )
        assert not perf_unrolled.converged
        assert psi_unrolled[0].item() == pytest.approx(2.0 / 3.0)
        psi_unrolled[0].backward()
        assert a_unrolled.grad is not None
        assert a_unrolled.grad.item() == pytest.approx(-2.0 / 9.0)

    def test_unconverged_primal_solve_without_grad_keeps_warning_path(
        self,
    ) -> None:
        a = torch.tensor(1.0, dtype=torch.float64)
        psi, performance = solve(
            _diagonal_two_cell(a),
            _entry(solver="PCG", preconditioner="none", maxIter=1),
            grad_mode=_ADJOINT,
        )
        assert not performance.converged
        assert psi[0].item() == pytest.approx(2.0 / 3.0)

    @pytest.mark.parametrize("solver", ["PCG", "PBiCG", "PBiCGStab"])
    def test_min_iter_with_zero_component_and_zero_output_gradient(
        self, solver: str
    ) -> None:
        """One component starts solved, the other has zero upstream gradient."""
        a = torch.tensor(1.0, dtype=torch.float64)
        source = a.new_tensor([[1.0, 0.0], [0.0, 0.0]], requires_grad=True)
        psi, performance = solve(
            _diagonal_two_cell(a, source=source),
            _entry(solver=solver, preconditioner="none", minIter=1),
        )
        assert performance.converged
        assert not performance.singular
        assert performance.components[1].n_iterations == 0
        torch.testing.assert_close(psi, source)
        psi[1, 1].backward()
        torch.testing.assert_close(
            source.grad, a.new_tensor([[0.0, 0.0], [0.0, 0.5]])
        )

    @pytest.mark.parametrize("min_iter", [2, 3])
    def test_min_iter_stops_at_exact_primal_and_adjoint_solutions(
        self, min_iter: int
    ) -> None:
        """PCG needs two forward steps and only one transposed step."""
        a = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        psi, performance = solve(
            _diagonal_two_cell(a),
            _entry(solver="PCG", preconditioner="none", minIter=min_iter),
        )
        assert performance.converged
        assert not performance.singular
        assert performance.n_iterations == 2
        psi[0].backward()
        assert a.grad is not None
        assert a.grad.item() == pytest.approx(-1.0)

    def test_rel_tol_allowed_when_absolute_tolerance_is_met(self) -> None:
        a = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        psi, performance = solve(
            _diagonal_two_cell(a),
            _entry(
                solver="PCG",
                preconditioner="none",
                tolerance=1e-12,
                relTol=0.1,
                maxIter=2,
            ),
            grad_mode=_ADJOINT,
        )
        assert performance.converged
        assert not performance.stopped_by_rel_tol
        psi[0].backward()
        assert a.grad is not None
        assert a.grad.item() == pytest.approx(-1.0)


class TestErrorHandling:
    def test_guess_shape_mismatch_raises(self) -> None:
        matrix = _matrix(make_grid())
        guess = torch.zeros((matrix.source.shape[0], 3), dtype=torch.float64)
        with pytest.raises(ValueError, match="same shape"):
            solve(matrix, _entry(solver="PCG"), guess)

    def test_unrolled_grad_mode_reaches_selected_solver(self) -> None:
        """Each non-Krylov solver's rejection is tested in its own file."""
        with pytest.raises(RuntimeError, match="unrolling"):
            solve(
                _matrix(make_grid()),
                _entry(solver="GAMG", nCellsInCoarsestLevel=4),
                grad_mode=SolverGradMode.UNROLLED,
            )

    def test_unconverged_forward_solve_rejects_implicit_adjoint(self) -> None:
        a = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        pattern = (
            r"forward linear solve \(PCG\).*did not converge"
            r".*1 iterations.*residual.*unrolled"
        )
        with pytest.raises(RuntimeError, match=pattern):
            solve(
                _diagonal_two_cell(a),
                _entry(solver="PCG", preconditioner="none", maxIter=1),
                grad_mode=_ADJOINT,
            )

    def test_vector_solve_reports_unconverged_component(self) -> None:
        grid = make_grid(resolution=(2, 1, 1))
        a = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        diag = torch.stack((a, a.new_tensor(1.0)))
        zeros = torch.zeros(grid.num_internal_faces, dtype=a.dtype)
        source = torch.ones((2, 2), dtype=a.dtype)
        matrix = FvMatrix(grid, diag, zeros, zeros, source)
        # Component 0 sees diag(1, 1) (converges in 1 PCG step);
        # component 1 gets +1 on cell 1 -> diag(1, 2) (needs 2 steps).
        coeffs = torch.tensor([[0.0, 1.0]], dtype=a.dtype)
        matrix = matrix.with_internal_coeffs(torch.tensor([1]), coeffs)
        with pytest.raises(
            RuntimeError, match=r"PCG, component \(1,\).*did not converge"
        ):
            solve(
                matrix,
                _entry(solver="PCG", preconditioner="none", maxIter=1),
                grad_mode=_ADJOINT,
            )

    def test_rel_tol_early_stop_rejects_adjoint_but_allows_primal(
        self,
    ) -> None:
        config = _entry(
            solver="PCG",
            preconditioner="none",
            tolerance=1e-12,
            relTol=0.5,
            maxIter=10,
        )
        primal, perf = solve(
            _diagonal_two_cell(torch.tensor(1.0, dtype=torch.float64)),
            config,
            grad_mode=_ADJOINT,
        )
        assert perf.converged
        assert perf.stopped_by_rel_tol
        assert primal[0].item() == pytest.approx(2.0 / 3.0)

        a = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        with pytest.raises(
            RuntimeError, match=r"stopped early on relTol.*relTol: 0"
        ):
            solve(_diagonal_two_cell(a), config, grad_mode=_ADJOINT)

    def test_singular_forward_solve_rejects_implicit_adjoint(self) -> None:
        a = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        with pytest.raises(RuntimeError, match=r"PCG.*singular"):
            solve(
                _diagonal_two_cell(a, second=0.0),
                _entry(solver="PCG", preconditioner="none", maxIter=5),
                grad_mode=_ADJOINT,
            )

    def test_non_finite_forward_solve_rejects_implicit_adjoint(self) -> None:
        a = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        source = torch.tensor([float("nan"), 1.0], dtype=torch.float64)
        with pytest.raises(RuntimeError, match=r"PCG.*non-finite"):
            solve(
                _diagonal_two_cell(a, source=source),
                _entry(solver="PCG", preconditioner="none", maxIter=5),
                grad_mode=_ADJOINT,
            )


def _solved(grid: AxisProjectedGrid) -> Tensor:
    psi, _ = solve(_matrix(grid), _entry(solver="PCG", preconditioner="DIC"))
    return psi


@pytest.mark.gpu
def test_solve_matches_cuda() -> None:
    """Converged PCG on both devices; compare at 1e-9."""
    assert_matches_cuda(_solved, make_grid(), rtol=1e-9, atol=1e-9)
