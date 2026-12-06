"""Diagonal, DIC, FDIC and DILU preconditioners on LDU systems."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from tests.helpers.matrices import dense_ldu, five_point_matrix
from torch import Tensor

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.linalg.interfaces import IPreconditioner
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.preconditioner import (
    DiagonalPreconditioner,
    DicPreconditioner,
    DiluPreconditioner,
    FdicPreconditioner,
    NoPreconditioner,
)


def _chain(n: int, *, skew: float = 0.0) -> LduSystem:
    """Tridiagonal chain, where incomplete factors are exact."""
    opts = {"dtype": torch.float64}
    cells = torch.arange(n - 1)
    return LduSystem.from_couplings(
        torch.full((n,), 3.0, **opts),
        cells,
        cells + 1,
        torch.full((n - 1,), -1.0 - skew, **opts),
        torch.full((n - 1,), -1.0 + skew, **opts),
    )


def _refined_cube() -> AxisProjectedGrid:
    """``6^3`` cube with a refined corner, so faces hang between levels."""
    return make_grid(
        (6, 6, 6),
        upper=(1.0, 1.0, 1.0),
        empty=(),
        target_level=1,
        refinement_regions=[((0.0, 0.0, 0.0), (0.5, 0.5, 0.5), 1)],
    )


def _sequential_ilu(
    system: LduSystem, residual: Tensor, *, symmetric: bool
) -> Tensor:
    """OpenFOAM's DIC / DILU, one face at a time in address order."""
    lower_addr = system.lower_addr.tolist()
    upper_addr = system.upper_addr.tolist()
    upper = system.upper.tolist()
    lower = upper if symmetric else system.lower.tolist()
    r_d = system.diag.tolist()
    for face, (low, up) in enumerate(zip(lower_addr, upper_addr, strict=True)):
        r_d[up] -= upper[face] * lower[face] / r_d[low]
    r_d = [1.0 / value for value in r_d]
    work = [r * value for r, value in zip(r_d, residual.tolist(), strict=True)]
    for face, (low, up) in enumerate(zip(lower_addr, upper_addr, strict=True)):
        work[up] -= r_d[up] * lower[face] * work[low]
    for face in reversed(range(len(lower_addr))):
        low, up = lower_addr[face], upper_addr[face]
        work[low] -= r_d[low] * upper[face] * work[up]
    return torch.tensor(work, dtype=residual.dtype)


def _residual() -> Tensor:
    return torch.tensor([1.0, -2.0, 0.5, 3.0, -1.0], dtype=torch.float64)


class TestNumerics:
    def test_none_returns_copy_of_residual(self) -> None:
        residual = _residual()
        preconditioner = NoPreconditioner()
        for result in (
            preconditioner.apply(residual),
            preconditioner.apply_transpose(residual),
        ):
            assert result is not residual
            torch.testing.assert_close(result, residual)

    def test_diagonal_scales_by_reciprocal(self) -> None:
        system = _chain(5)
        residual = _residual()
        result = DiagonalPreconditioner(system).apply(residual)
        torch.testing.assert_close(result, residual / 3.0)

    def test_diagonal_zero_entry_gives_zero_correction(self) -> None:
        empty = torch.empty(0, dtype=torch.int64)
        values = torch.empty(0, dtype=torch.float64)
        diag = torch.tensor([2.0, 0.0], dtype=torch.float64)
        system = LduSystem.from_couplings(diag, empty, empty, values, values)
        residual = torch.tensor([4.0, 5.0], dtype=torch.float64)
        preconditioner = DiagonalPreconditioner(system)
        expected = torch.tensor([2.0, 0.0], dtype=torch.float64)
        torch.testing.assert_close(preconditioner.apply(residual), expected)
        torch.testing.assert_close(
            preconditioner.apply_transpose(residual), expected
        )

    @pytest.mark.parametrize(
        "kind", [DicPreconditioner, FdicPreconditioner, DiluPreconditioner]
    )
    def test_chain_factor_is_exact_inverse(
        self, kind: type[IPreconditioner]
    ) -> None:
        system = _chain(5)
        residual = _residual()
        expected = torch.linalg.solve(dense_ldu(system), residual)
        result = kind(system).apply(residual)  # type: ignore[call-arg]
        torch.testing.assert_close(result, expected)

    def test_dilu_on_asymmetric_chain_inverts_matrix_and_transpose(
        self,
    ) -> None:
        system = _chain(5, skew=0.4)
        dense = dense_ldu(system)
        residual = _residual()
        preconditioner = DiluPreconditioner(system)
        torch.testing.assert_close(
            preconditioner.apply(residual),
            torch.linalg.solve(dense, residual),
        )
        torch.testing.assert_close(
            preconditioner.apply_transpose(residual),
            torch.linalg.solve(dense.T, residual),
        )

    @pytest.mark.parametrize("kind", [DicPreconditioner, FdicPreconditioner])
    def test_symmetric_factor_transpose_matches_apply(
        self, kind: type[IPreconditioner]
    ) -> None:
        system = LduSystem.from_matrix(five_point_matrix(make_grid()))
        residual = torch.linspace(
            -1.0, 1.0, system.n_cells, dtype=torch.float64
        )
        preconditioner = kind(system)  # type: ignore[call-arg]
        torch.testing.assert_close(
            preconditioner.apply_transpose(residual),
            preconditioner.apply(residual),
        )

    def test_fdic_matches_dic_on_grid(self) -> None:
        system = LduSystem.from_matrix(five_point_matrix(make_grid()))
        residual = torch.cos(torch.arange(system.n_cells, dtype=torch.float64))
        torch.testing.assert_close(
            FdicPreconditioner(system).apply(residual),
            DicPreconditioner(system).apply(residual),
        )

    @pytest.mark.parametrize(
        ("kind", "skew"),
        [
            (DiagonalPreconditioner, 0.0),
            (DicPreconditioner, 0.0),
            (FdicPreconditioner, 0.0),
            (DiluPreconditioner, 0.3),
        ],
    )
    def test_grid_preconditioner_reduces_residual(
        self, kind: type[IPreconditioner], skew: float
    ) -> None:
        system = LduSystem.from_matrix(
            five_point_matrix(make_grid(), skew=skew)
        )
        residual = torch.sin(torch.arange(system.n_cells, dtype=torch.float64))
        step = kind(system).apply(residual)  # type: ignore[call-arg]
        remaining = residual - system.amul(step)
        assert remaining.norm() < 0.5 * residual.norm()

    @pytest.mark.parametrize(
        ("kind", "skew"),
        [
            (DicPreconditioner, 0.0),
            (FdicPreconditioner, 0.0),
            (DiluPreconditioner, 0.3),
        ],
    )
    def test_wavefront_sweep_matches_the_sequential_loop(
        self, kind: type[IPreconditioner], skew: float
    ) -> None:
        """Batched sweeps reproduce OpenFOAM's cell-by-cell substitution."""
        grid = _refined_cube()
        system = LduSystem.from_matrix(five_point_matrix(grid, skew=skew))
        residual = torch.sin(torch.arange(system.n_cells, dtype=torch.float64))
        expected = _sequential_ilu(system, residual, symmetric=skew == 0.0)
        actual = kind(system).apply(residual)  # type: ignore[call-arg]
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        assert len(system.graph.forward_levels) < system.n_cells // 10

    def test_correction_does_not_track_coefficient_gradient(self) -> None:
        system = _chain(5)
        diag = system.diag.clone().requires_grad_(True)
        tracked = LduSystem(diag, system.upper, system.lower, system.graph)
        result = DiluPreconditioner(tracked).apply(_residual())
        assert not result.requires_grad

    @pytest.mark.parametrize(
        ("kind", "skew"),
        [
            (DicPreconditioner, 0.0),
            (FdicPreconditioner, 0.0),
            (DiluPreconditioner, 0.3),
        ],
    )
    @pytest.mark.parametrize("transpose", [False, True])
    def test_residual_gradient_is_the_transposed_sweep(
        self, kind: type[IPreconditioner], skew: float, transpose: bool
    ) -> None:
        """An unrolled solve differentiates through the residual.

        The factors are detached, so the sweep is a fixed linear map ``S``
        of the residual and its vector-Jacobian product is ``S^T g``.
        """
        system = LduSystem.from_matrix(
            five_point_matrix(make_grid(), skew=skew)
        )
        preconditioner = kind(system)  # type: ignore[call-arg]
        apply = (
            preconditioner.apply_transpose
            if transpose
            else preconditioner.apply
        )
        residual = torch.sin(
            torch.arange(system.n_cells, dtype=torch.float64)
        ).requires_grad_(True)
        assert torch.autograd.gradcheck(apply, (residual,))


def _dilu(grid: AxisProjectedGrid, residual: Tensor) -> tuple[Tensor, Tensor]:
    system = LduSystem.from_matrix(five_point_matrix(grid, skew=0.3))
    preconditioner = DiluPreconditioner(system)
    return (
        preconditioner.apply(residual),
        preconditioner.apply_transpose(residual),
    )


@pytest.mark.gpu
def test_dilu_matches_cuda() -> None:
    grid = make_grid()
    residual = torch.linspace(-1.0, 1.0, grid.num_cells, dtype=grid.dtype)
    assert_matches_cuda(_dilu, grid, residual)
