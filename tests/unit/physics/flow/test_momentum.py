"""Assembly, weighting and solution of the incompressible momentum equation."""

from __future__ import annotations

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.flow import InletOutletBC
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.equation.context import SolvePass, TimeLevel
from gridfoam.equation.weighted import WeightedEquation
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import FvSolutionConfig
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import BoundaryKind, EquationName
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.field_names import FieldName
from gridfoam.meta.term_names import (
    OperatorWeights,
    ddt_name,
    div_name,
    laplacian_name,
    stress_divergence_name,
)
from gridfoam.physics.flow.momentum import MomentumEquation
from gridfoam.utils.dimensions import (
    DimensionMismatchError,
    dimless,
    dimVelocity,
    dimViscosity,
    dimVolumetricFlux,
)

_MOMENTUM_TERMS = {
    ddt_name(FieldName("U")),
    div_name(FieldName("U")),
    laplacian_name(FieldName("U"), FieldName("nuEff")),
    stress_divergence_name(FieldName("U")),
}

DTYPE = torch.float64
INLET = (5.0, 0.0, 0.0)


def _vector(x: float, y: float = 0.0, z: float = 0.0) -> Tensor:
    return torch.tensor([x, y, z], dtype=DTYPE)


def _velocity(
    grid: IGrid,
    data: Tensor | None = None,
    special: dict[PatchName, BoundaryCondition] | None = None,
    *,
    name: str = "U",
    corrected: bool = True,
) -> CellField:
    """Zero-gradient velocity with ``special`` patches replaced."""
    overrides = {} if special is None else special
    conditions: dict[PatchName, BoundaryCondition] = {}
    for patch in grid.patches:
        if patch in (Patch.Z_MINUS, Patch.Z_PLUS):
            conditions[patch] = EmptyBC()
        else:
            conditions[patch] = overrides.get(patch, ZeroGradientBC())
    field = CellField.zeros(
        grid,
        dimVelocity,
        (3,),
        name=FieldName(name),
        boundary_conditions=conditions,
    )
    field = field if data is None else field.with_data(data)
    return correct_boundary(field) if corrected else field


def _phi(grid: IGrid, value: float = 0.0) -> FaceField:
    return FaceField.filled(
        grid, dimVolumetricFlux, value, name=FieldName("phi")
    )


def _equation(
    schemes: FvDiscretization,
    grid: IGrid,
    *,
    nu: CellField | float = 0.1,
    phi: FaceField | None = None,
) -> MomentumEquation:
    if not isinstance(nu, CellField):
        nu = correct_boundary(
            CellField.uniform(
                grid,
                nu,
                dimViscosity,
                name=FieldName("nuEff"),
                boundary_conditions={
                    name: ZeroGradientBC() for name in grid.patches
                },
            )
        )
    return MomentumEquation(schemes, _phi(grid) if phi is None else phi, nu)


def _weighted(
    schemes: FvDiscretization,
    grid: IGrid,
    *,
    nu: CellField | float = 0.1,
    phi: FaceField | None = None,
    operators: OperatorWeights | None = None,
) -> WeightedEquation:
    return WeightedEquation(_equation(schemes, grid, nu=nu, phi=phi), operators)


def _step_ready(velocity: CellField, dt: float) -> CellField:
    return velocity.store_old_time(dt)


class TestErrorHandling:
    def test_velocity_must_be_named_u(self, schemes: FvDiscretization) -> None:
        grid = make_grid()
        equation = _equation(schemes, grid)
        with pytest.raises(ValueError, match="requires the field name U"):
            equation.assemble(_velocity(grid, name="V"))

    def test_unnamed_velocity_is_rejected(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        equation = _equation(schemes, grid)
        field = _velocity(grid).with_name(FieldName(""))
        with pytest.raises(ValueError, match="requires the field name U"):
            equation.assemble(field)

    def test_velocity_dimension_is_checked(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        equation = _equation(schemes, grid)
        with pytest.raises(DimensionMismatchError):
            equation.assemble(_velocity(grid).with_dimension(dimless))

    def test_flux_dimension_is_checked(self, schemes: FvDiscretization) -> None:
        grid = make_grid()
        phi = _phi(grid).with_dimension(dimless)
        equation = _equation(schemes, grid, phi=phi)
        with pytest.raises(DimensionMismatchError):
            equation.assemble(_velocity(grid))

    def test_viscosity_field_dimension_is_checked(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        nu = CellField.uniform(grid, 0.1, dimless, name=FieldName("nuEff"))
        equation = _equation(schemes, grid, nu=nu)
        with pytest.raises(DimensionMismatchError):
            equation.assemble(_velocity(grid))

    def test_vector_viscosity_field_is_rejected(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        nu = CellField.zeros(
            grid, dimViscosity, component_shape=(3,), name=FieldName("nuEff")
        )
        equation = _equation(schemes, grid, nu=nu)
        with pytest.raises(ValueError):
            equation.assemble(_velocity(grid))


class TestNumerics:
    def test_assembled_terms_are_the_momentum_terms(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        velocity = _step_ready(_velocity(grid), 0.1)
        terms = _equation(schemes, grid).assemble(velocity, TimeLevel(0.1))
        assert set(terms) == _MOMENTUM_TERMS

    def test_equation_identity_selects_the_momentum_weights(
        self, schemes: FvDiscretization
    ) -> None:
        assert _equation(schemes, make_grid()).name is EquationName.MOMENTUM

    @pytest.mark.parametrize("dt", [0.5, 0.01])
    def test_time_derivative_diagonal_is_volume_over_dt(
        self, schemes: FvDiscretization, dt: float
    ) -> None:
        grid = make_grid()
        velocity = _step_ready(_velocity(grid), dt)
        terms = _equation(schemes, grid).assemble(velocity, TimeLevel(dt))
        torch.testing.assert_close(
            terms[ddt_name(FieldName("U"))].D(), grid.cell_volumes / dt
        )

    def test_steady_assembly_has_no_time_derivative(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        terms = _equation(schemes, grid).assemble(_velocity(grid))
        ddt = terms[ddt_name(FieldName("U"))]
        torch.testing.assert_close(ddt.D(), torch.zeros_like(ddt.D()))
        torch.testing.assert_close(ddt.source, torch.zeros_like(ddt.source))

    def test_stationary_flow_without_flux_has_no_residual(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        data = torch.zeros(grid.num_cells, 3, dtype=DTYPE)
        data[:, 0] = 2.0
        velocity = _step_ready(_velocity(grid, data), 0.1)
        equation = _weighted(schemes, grid)
        matrix = equation.matrix(velocity, TimeLevel(0.1))
        torch.testing.assert_close(
            matrix.residual(velocity.data), torch.zeros_like(data)
        )

    def test_diffusion_adds_to_the_diagonal(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        velocity = _step_ready(_velocity(grid), 0.1)
        diffusive = _weighted(schemes, grid, nu=1.0).matrix(
            velocity, TimeLevel(0.1)
        )
        inviscid = _weighted(schemes, grid, nu=0.0).matrix(
            velocity, TimeLevel(0.1)
        )
        assert torch.all(diffusive.D() > inviscid.D())

    def test_weights_default_to_one(self, schemes: FvDiscretization) -> None:
        grid = make_grid()
        velocity = _step_ready(_velocity(grid), 0.1)
        weighted = _weighted(
            schemes,
            grid,
            operators={
                (EquationName.MOMENTUM, ddt_name(FieldName("U"))): torch.tensor(
                    1.0
                ),
            },
        ).matrix(velocity, TimeLevel(0.1))
        plain = _weighted(schemes, grid).matrix(velocity, TimeLevel(0.1))
        torch.testing.assert_close(weighted.D(), plain.D())

    def test_weights_scale_their_term_only(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        velocity = _step_ready(_velocity(grid), 0.1)
        diffusion_off: OperatorWeights = {
            (
                EquationName.MOMENTUM,
                laplacian_name(FieldName("U"), FieldName("nuEff")),
            ): (torch.tensor(0.0)),
            (EquationName.MOMENTUM, stress_divergence_name(FieldName("U"))): (
                torch.tensor(0.0)
            ),
        }
        matrix = _weighted(
            schemes, grid, nu=1.0, operators=diffusion_off
        ).matrix(velocity, TimeLevel(0.1))
        torch.testing.assert_close(matrix.D(), grid.cell_volumes / 0.1)

    def test_weights_of_another_equation_are_ignored(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        velocity = _step_ready(_velocity(grid), 0.1)
        other: OperatorWeights = {
            (EquationName.TEMPERATURE, ddt_name(FieldName("U"))): torch.tensor(
                0.0
            ),
        }
        weighted = _weighted(schemes, grid, operators=other).matrix(
            velocity, TimeLevel(0.1)
        )
        plain = _weighted(schemes, grid).matrix(velocity, TimeLevel(0.1))
        torch.testing.assert_close(weighted.D(), plain.D())

    def test_correct_applies_inlet_value_on_inflow(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        velocity = _velocity(
            grid,
            special={Patch.X_PLUS: InletOutletBC(_vector(*INLET))},
            corrected=False,
        )
        equation = _equation(schemes, grid, phi=_phi(grid, -1.0))
        face = self._patch_values(equation.correct(velocity), Patch.X_PLUS)
        torch.testing.assert_close(face, _vector(*INLET).expand_as(face))

    def test_correct_is_zero_gradient_on_outflow(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        data = torch.zeros(grid.num_cells, 3, dtype=DTYPE)
        data[:, 0] = 2.0
        velocity = _velocity(
            grid,
            data,
            {Patch.X_PLUS: InletOutletBC(_vector(*INLET))},
            corrected=False,
        )
        equation = _equation(schemes, grid, phi=_phi(grid, 1.0))
        face = self._patch_values(equation.correct(velocity), Patch.X_PLUS)
        torch.testing.assert_close(face, _vector(2.0).expand_as(face))

    @staticmethod
    def _patch_values(field: CellField, patch: PatchName) -> Tensor:
        assert field.boundary is not None
        assert field.boundary.values is not None
        (block,) = field.grid.patches[patch]
        psi = field.boundary.values.psi
        assert block.kind is BoundaryKind.DOMAIN
        return psi.boundary_side(block.kind, block.side)[block.idx]

    def test_solve_returns_the_linear_diffusion_profile(
        self, schemes: FvDiscretization, solution: SolverProvider
    ) -> None:
        grid = make_grid()
        velocity = _velocity(
            grid,
            special={
                Patch.X_MINUS: DirichletBC(_vector(0.0)),
                Patch.X_PLUS: DirichletBC(_vector(1.0)),
            },
        )
        off: OperatorWeights = {
            (EquationName.MOMENTUM, stress_divergence_name(FieldName("U"))): (
                torch.tensor(0.0)
            ),
        }
        result = _weighted(schemes, grid, nu=0.3, operators=off).solve(
            velocity, solution
        )
        expected = torch.zeros(grid.num_cells, 3, dtype=DTYPE)
        expected[:, 0] = grid.cell_centers[:, 0]
        torch.testing.assert_close(result.field.data, expected)
        assert result.field.boundary is not None
        assert result.field.boundary.values is not None
        assert set(result.terms) == _MOMENTUM_TERMS

    def test_final_flag_selects_the_final_solver_entry(
        self, schemes: FvDiscretization
    ) -> None:
        grid = make_grid()
        velocity = _step_ready(_velocity(grid), 0.1)
        provider = SolverProvider(
            FvSolutionConfig.model_validate(
                {
                    "solvers": {
                        "UFinal": {
                            "solver": "PBiCGStab",
                            "tolerance": 1e-12,
                            "relTol": 0,
                        }
                    }
                }
            )
        )
        equation = _weighted(schemes, grid)
        with pytest.raises(KeyError):
            equation.solve(velocity, provider, time=TimeLevel(0.1))
        result = equation.solve(
            velocity, provider, SolvePass(final=True), TimeLevel(0.1)
        )
        torch.testing.assert_close(
            result.field.data, torch.zeros_like(result.field.data)
        )

    @pytest.mark.gpu
    def test_assembled_matrix_matches_cuda(
        self, schemes: FvDiscretization
    ) -> None:
        def run(grid: IGrid) -> Tensor:
            data = torch.zeros(
                grid.num_cells, 3, dtype=DTYPE, device=grid.device
            )
            data[:, 0] = grid.cell_centers[:, 0] ** 2
            velocity = _step_ready(_velocity(grid, data), 0.1)
            matrix = _weighted(schemes, grid, nu=0.2).matrix(
                velocity, TimeLevel(0.1)
            )
            return torch.cat([matrix.D().flatten(), matrix.source.flatten()])

        assert_matches_cuda(run, make_grid())
