"""Shared assembly, wall treatment and nut refresh of turbulence transport."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
import torch
from pydantic import TypeAdapter
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.algorithm.result import SolveRecord
from gridfoam.boundary.conditions.basic import DirichletBC
from gridfoam.boundary.conditions.wall import (
    EpsilonWallFunctionBC,
    NutKWallFunctionBC,
    wall_cell_dissipation,
)
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.interface import IGrid
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.flux import flux
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import FvSolutionConfig
from gridfoam.meta.config.property import TurbulenceConfig
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import FieldName
from gridfoam.meta.term_names import (
    TermName,
)
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.physics.turbulence.transport._assembly import (
    clamp_and_correct,
    correct_dissipation,
    extrapolated,
    gradient_or_none,
    lagged_nut,
    pin_wall_cells,
    rebuild_nut_state,
    require_scalar,
    reuse_viscosity,
    solve_transport,
    strain_production,
    vector_laplacian,
    velocity_divergence,
    velocity_gradient,
    wall_generation,
)
from gridfoam.utils.dimensions import (
    dimless,
    dimTurbulentDissipationRate,
    dimTurbulentKineticEnergy,
    dimVelocity,
    dimViscosity,
)

if TYPE_CHECKING:
    from tests.unit.physics.turbulence.conftest import ShearFlow

DTYPE = torch.float64
ADAPTER: TypeAdapter[TurbulenceConfig] = TypeAdapter(TurbulenceConfig)
K_EPSILON = ADAPTER.validate_python(
    {"simulationType": "RAS", "model": "kEpsilon"}
)
SMAGORINSKY = ADAPTER.validate_python(
    {"simulationType": "LES", "model": "Smagorinsky"}
)
CMU = 0.09
SOURCE = TermName("source")
SINK = TermName("sink")


def _eps_wall(flow: ShearFlow, value: float = 1.0) -> CellField:
    """Dissipation with an ``epsilonWallFunction`` on the lower wall."""
    field = flow.scalar(
        "epsilon",
        value,
        dimTurbulentDissipationRate,
        {Patch.Y_MINUS: EpsilonWallFunctionBC()},
        corrected=False,
    )
    return correct_dissipation(
        field,
        phi=flow.phi(),
        nu=flow.nu(),
        k=flow.scalar("k", 1.0, dimTurbulentKineticEnergy),
    )


def _wall_cells(flow: ShearFlow) -> Tensor:
    """Cells that touch the lower wall."""
    return flow.grid.cell_centers[:, 1] < 0.2


def _decay_terms(
    flow: ShearFlow, coefficient: float, source: float
) -> dict[TermName, FvMatrix]:
    """``coefficient * phi = source`` as an Sp and a source matrix."""
    zero = FvMatrix.zeros(flow.grid, ())
    volume = flow.grid.cell_volumes
    return {
        SINK: zero.sp(torch.full_like(volume, coefficient)),
        SOURCE: zero.add_source(volume * source),
    }


def _provider(relaxation: float | None = None) -> SolverProvider:
    data: dict[str, object] = {
        "solvers": {
            "k": {"solver": "PBiCGStab", "tolerance": 1e-14, "relTol": 0}
        }
    }
    if relaxation is not None:
        data["relaxationFactors"] = {"equations": {"k": relaxation}}
    return SolverProvider(FvSolutionConfig.model_validate(data))


class TestErrorHandling:
    def test_missing_scalar_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="k must be a scalar cell field"):
            require_scalar(None, FieldName("k"))

    def test_vector_is_not_a_scalar(self, flow: ShearFlow) -> None:
        with pytest.raises(ValueError, match="k must be a scalar cell field"):
            require_scalar(
                flow.velocity().with_name(FieldName("k")), FieldName("k")
            )

    def test_scalar_must_carry_the_expected_name(self, flow: ShearFlow) -> None:
        field = flow.scalar("epsilon", 1.0, dimTurbulentKineticEnergy)
        with pytest.raises(ValueError, match="k requires the field name k"):
            require_scalar(field, FieldName("k"))

    def test_nut_wall_function_requires_k(self, flow: ShearFlow) -> None:
        template = flow.scalar(
            "nut",
            0.0,
            dimViscosity,
            {Patch.Y_MINUS: NutKWallFunctionBC()},
            corrected=False,
        )
        state = TurbulenceState(
            flow.nu(),
            epsilon=flow.scalar("epsilon", 1.0, dimTurbulentDissipationRate),
            nut=template,
        )
        with pytest.raises(ValueError, match="nutkWallFunction requires k"):
            lagged_nut(
                K_EPSILON,
                state,
                flow.velocity(),
                flow.phi(),
                torch.zeros(flow.grid.num_cells, 3, 3, dtype=DTYPE),
                None,
                state.epsilon,
            )


class TestNumerics:
    def test_require_scalar_returns_the_field(self, flow: ShearFlow) -> None:
        field = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
        assert require_scalar(field, FieldName("k")) is field

    def test_vector_laplacian_of_a_quadratic_profile(
        self, fine_flow: ShearFlow, schemes: FvDiscretization
    ) -> None:
        grid = fine_flow.grid
        data = torch.zeros(grid.num_cells, 3, dtype=DTYPE)
        data[:, 0] = grid.cell_centers[:, 0] ** 2
        velocity = CellField(
            grid, data, dimVelocity, name=FieldName("U")
        ).with_boundary_conditions(
            fine_flow.conditions(
                {
                    Patch.X_MINUS: DirichletBC(torch.zeros(3, dtype=DTYPE)),
                    Patch.X_PLUS: DirichletBC(
                        torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE)
                    ),
                }
            )
        )
        laplacian = vector_laplacian(velocity, fine_flow.phi(), schemes)
        x = grid.cell_centers[:, 0]
        core = (x > 0.3) & (x < 0.7)
        expected = torch.zeros(int(core.sum()), 3, dtype=DTYPE)
        expected[:, 0] = 2.0
        torch.testing.assert_close(laplacian[core], expected)

    @pytest.mark.parametrize("rate", [0.5, 3.0])
    def test_strain_production_of_simple_shear(self, rate: float) -> None:
        gradient = torch.zeros(4, 3, 3, dtype=DTYPE)
        gradient[:, 0, 1] = rate
        torch.testing.assert_close(
            strain_production(gradient),
            torch.full((4,), rate**2, dtype=DTYPE),
        )

    def test_strain_production_of_an_axisymmetric_stretch(self) -> None:
        # dev(2 symm) = diag(-2, 0, 2) for diag(1, 2, 3): 1(-2) + 3(2) = 4.
        gradient = torch.zeros(1, 3, 3, dtype=DTYPE)
        gradient[0] = torch.diag(torch.tensor([1.0, 2.0, 3.0], dtype=DTYPE))
        torch.testing.assert_close(
            strain_production(gradient), torch.tensor([4.0], dtype=DTYPE)
        )

    @pytest.mark.gpu
    def test_strain_production_matches_cuda(self) -> None:
        generator = torch.Generator().manual_seed(2)
        gradient = torch.randn(5, 3, 3, generator=generator, dtype=DTYPE)
        assert_matches_cuda(strain_production, gradient)

    def test_velocity_gradient_of_simple_shear(
        self, flow: ShearFlow, schemes: FvDiscretization
    ) -> None:
        gradient = velocity_gradient(flow.velocity(2.0), flow.phi(), schemes)
        expected = torch.zeros(flow.grid.num_cells, 3, 3, dtype=DTYPE)
        expected[:, 0, 1] = 2.0
        torch.testing.assert_close(gradient, expected)

    def test_gradient_is_only_formed_when_the_model_reads_it(
        self, flow: ShearFlow, schemes: FvDiscretization
    ) -> None:
        velocity, phi = flow.velocity(2.0), flow.phi()
        assert gradient_or_none(K_EPSILON, velocity, phi, schemes) is None
        gradient = gradient_or_none(SMAGORINSKY, velocity, phi, schemes)
        assert gradient is not None
        torch.testing.assert_close(
            gradient, velocity_gradient(velocity, phi, schemes)
        )

    def test_velocity_divergence_of_a_uniform_stretch(
        self, fine_flow: ShearFlow
    ) -> None:
        # U = (x, 0, 0) with exact wall values: div(phi) = 1 per volume.
        grid = fine_flow.grid
        data = torch.zeros(grid.num_cells, 3, dtype=DTYPE)
        data[:, 0] = grid.cell_centers[:, 0]
        velocity = CellField(
            grid, data, dimVelocity, name=FieldName("U")
        ).with_boundary_conditions(
            fine_flow.conditions(
                {
                    Patch.X_MINUS: DirichletBC(torch.zeros(3, dtype=DTYPE)),
                    Patch.X_PLUS: DirichletBC(
                        torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE)
                    ),
                }
            )
        )
        divergence = velocity_divergence(flux(correct_boundary(velocity)))
        torch.testing.assert_close(
            divergence, torch.ones(grid.num_cells, dtype=DTYPE)
        )

    def test_divergence_free_flux(self, flow: ShearFlow) -> None:
        torch.testing.assert_close(
            velocity_divergence(flow.phi(0.0)),
            torch.zeros(flow.grid.num_cells, dtype=DTYPE),
        )

    def test_extrapolated_is_a_zero_gradient_scalar(
        self, flow: ShearFlow
    ) -> None:
        like = flow.nu()
        data = torch.linspace(1.0, 2.0, flow.grid.num_cells, dtype=DTYPE)
        field = extrapolated(like, data, FieldName("dk_eff"))
        torch.testing.assert_close(field.data, data)
        assert field.name == "dk_eff"
        assert field.dimension == dimViscosity
        assert field.boundary is not None
        assert field.boundary.values is not None
        assert set(field.boundary.patches) == set(flow.grid.patches)

    def test_extrapolated_accepts_a_dimension(self, flow: ShearFlow) -> None:
        field = extrapolated(
            flow.nu(),
            torch.ones(flow.grid.num_cells, dtype=DTYPE),
            FieldName("k"),
            dimless,
        )
        assert field.dimension == dimless

    def test_clamp_replaces_a_nonpositive_cell_by_its_face_average(
        self, flow: ShearFlow
    ) -> None:
        # Cell 5 is interior with four neighbours of value 2, so its
        # face values are 1 and the average is 1.
        data = torch.full((flow.grid.num_cells,), 2.0, dtype=DTYPE)
        data[5] = -1.0
        field = flow.scalar("k", 2.0, dimTurbulentKineticEnergy).with_data(data)
        bounded = clamp_and_correct(field, 0.0, flow.phi())
        expected = data.clone()
        expected[5] = 1.0
        torch.testing.assert_close(bounded.data, expected)

    def test_clamp_raises_a_small_positive_cell_to_the_floor(
        self, flow: ShearFlow
    ) -> None:
        data = torch.full((flow.grid.num_cells,), 2.0, dtype=DTYPE)
        data[5] = 0.2
        data[6] = -1.0
        field = flow.scalar("k", 2.0, dimTurbulentKineticEnergy).with_data(data)
        bounded = clamp_and_correct(field, 0.5, flow.phi())
        assert bounded.data[5] == pytest.approx(0.5)
        assert torch.all(bounded.data >= 0.5)

    def test_clamp_leaves_a_valid_field_untouched(
        self, flow: ShearFlow
    ) -> None:
        data = torch.linspace(0.5, 3.0, flow.grid.num_cells, dtype=DTYPE)
        field = flow.scalar("k", 1.0, dimTurbulentKineticEnergy).with_data(data)
        torch.testing.assert_close(
            clamp_and_correct(field, 0.1, flow.phi()).data, data
        )

    def test_clamp_corrects_the_boundary_with_the_supplied_function(
        self, flow: ShearFlow
    ) -> None:
        seen: list[CellField] = []

        def record(field: CellField) -> CellField:
            seen.append(field)
            return field

        field = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
        clamp_and_correct(field, 0.1, flow.phi(), record)
        assert len(seen) == 1

    @pytest.mark.gpu
    def test_clamp_matches_cuda(self) -> None:
        def run(grid: IGrid) -> Tensor:
            data = torch.linspace(
                -1.0, 2.0, grid.num_cells, dtype=DTYPE, device=grid.device
            )
            field = CellField(
                grid, data, dimTurbulentKineticEnergy, name=FieldName("k")
            )
            return clamp_and_correct(
                field,
                0.1,
                FaceField.filled(grid, dimless, 0.0),
                lambda bounded: bounded,
            ).data

        assert_matches_cuda(run, make_grid())

    def test_without_walls_nothing_is_pinned(self, flow: ShearFlow) -> None:
        epsilon = flow.scalar("epsilon", 1.0, dimTurbulentDissipationRate)
        k = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
        out, fixed = pin_wall_cells(epsilon, flow.phi(), nu=flow.nu(), k=k)
        assert fixed is None
        torch.testing.assert_close(out.data, epsilon.data)

    def test_wall_cells_are_pinned_to_the_wall_function(
        self, flow: ShearFlow
    ) -> None:
        epsilon = _eps_wall(flow, 1.0)
        k = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
        nu = flow.nu()
        out, fixed = pin_wall_cells(epsilon, flow.phi(), nu=nu, k=k)
        wall = wall_cell_dissipation(epsilon, nu=nu, k=k)
        assert fixed is not None
        assert wall is not None
        cells, values = fixed
        assert set(cells.tolist()) == set(
            torch.nonzero(_wall_cells(flow)).flatten().tolist()
        )
        torch.testing.assert_close(values, wall[0][cells])
        torch.testing.assert_close(out.data[cells], values)
        other = ~_wall_cells(flow)
        torch.testing.assert_close(out.data[other], epsilon.data[other])
        assert torch.all(values > 0.0)

    def test_dissipation_boundary_equals_the_adjacent_wall_cell(
        self, flow: ShearFlow
    ) -> None:
        epsilon = _eps_wall(flow, 1.0)
        k = flow.scalar("k", 2.0, dimTurbulentKineticEnergy)
        corrected = correct_dissipation(
            epsilon, phi=flow.phi(), nu=flow.nu(), k=k
        )
        assert corrected.boundary is not None
        assert corrected.boundary.values is not None
        block = flow.grid.patches[Patch.Y_MINUS][0]
        face = corrected.boundary.values.psi.boundary_side(
            block.kind, block.side
        )[block.idx]
        wall = wall_cell_dissipation(epsilon, nu=flow.nu(), k=k)
        assert wall is not None
        torch.testing.assert_close(face, wall[0][block.adj_cells])

    def test_dissipation_without_a_wall_function_is_plain_correction(
        self, flow: ShearFlow
    ) -> None:
        epsilon = flow.scalar("epsilon", 1.5, dimTurbulentDissipationRate)
        corrected = correct_dissipation(
            epsilon,
            phi=flow.phi(),
            nu=flow.nu(),
            k=flow.scalar("k", 1.0, dimTurbulentKineticEnergy),
        )
        torch.testing.assert_close(corrected.data, epsilon.data)

    def test_wall_generation_without_boundary_conditions_is_unchanged(
        self, flow: ShearFlow
    ) -> None:
        generation = torch.full((flow.grid.num_cells,), 5.0, dtype=DTYPE)
        bare = CellField.zeros(
            flow.grid, dimTurbulentDissipationRate, name=FieldName("epsilon")
        )
        out = wall_generation(
            generation,
            flow.velocity(),
            flow.nu(),
            flow.scalar("nut", 0.01, dimViscosity),
            flow.scalar("k", 1.0, dimTurbulentKineticEnergy),
            bare,
        )
        torch.testing.assert_close(out, generation)

    def test_wall_generation_without_a_wall_function_is_unchanged(
        self, flow: ShearFlow
    ) -> None:
        generation = torch.full((flow.grid.num_cells,), 5.0, dtype=DTYPE)
        out = wall_generation(
            generation,
            flow.velocity(),
            flow.nu(),
            flow.scalar("nut", 0.01, dimViscosity),
            flow.scalar("k", 1.0, dimTurbulentKineticEnergy),
            flow.scalar("epsilon", 1.0, dimTurbulentDissipationRate),
        )
        torch.testing.assert_close(out, generation)

    def test_wall_generation_replaces_only_the_wall_cells(
        self, flow: ShearFlow
    ) -> None:
        generation = torch.full((flow.grid.num_cells,), 5.0, dtype=DTYPE)
        out = wall_generation(
            generation,
            flow.velocity(2.0),
            flow.nu(),
            flow.scalar("nut", 0.01, dimViscosity),
            flow.scalar("k", 1.0, dimTurbulentKineticEnergy),
            _eps_wall(flow),
        )
        wall = _wall_cells(flow)
        torch.testing.assert_close(out[~wall], generation[~wall])
        assert torch.all(out[wall] > 0.0)
        assert torch.all(out[wall] != generation[wall])

    def test_wall_generation_grows_with_the_wall_slip(
        self, flow: ShearFlow
    ) -> None:
        generation = torch.zeros(flow.grid.num_cells, dtype=DTYPE)

        def at(rate: float) -> Tensor:
            return wall_generation(
                generation,
                flow.velocity(rate),
                flow.nu(),
                flow.scalar("nut", 0.01, dimViscosity),
                flow.scalar("k", 1.0, dimTurbulentKineticEnergy),
                _eps_wall(flow),
            )

        wall = _wall_cells(flow)
        assert torch.all(at(4.0)[wall] > at(1.0)[wall])
        torch.testing.assert_close(
            at(0.0)[wall], torch.zeros_like(at(0.0)[wall])
        )

    @pytest.mark.parametrize("floor", [0.0, 0.3])
    def test_solve_returns_the_balance_of_sink_and_source(
        self, flow: ShearFlow, floor: float
    ) -> None:
        # 2 phi = 3 gives 1.5 in every cell.
        field = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
        solved, performance = solve_transport(
            field,
            _decay_terms(flow, 2.0, 3.0),
            flow.phi(),
            _provider(),
            {},
            equation_name=EquationName.TURBULENT_KINETIC_ENERGY,
            final=False,
            floor=floor,
        )
        torch.testing.assert_close(
            solved.data, torch.full((flow.grid.num_cells,), 1.5, dtype=DTYPE)
        )
        assert performance.converged
        assert solved.boundary is not None
        assert solved.boundary.values is not None

    def test_weights_scale_the_named_terms(self, flow: ShearFlow) -> None:
        field = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
        weights: dict[tuple[EquationName, TermName], Tensor] = {
            (EquationName.TURBULENT_KINETIC_ENERGY, SOURCE): torch.tensor(2.0),
            (EquationName.DISSIPATION_RATE, SINK): torch.tensor(100.0),
        }
        solved, _ = solve_transport(
            field,
            _decay_terms(flow, 2.0, 3.0),
            flow.phi(),
            _provider(),
            weights,
            equation_name=EquationName.TURBULENT_KINETIC_ENERGY,
            final=False,
            floor=0.0,
        )
        torch.testing.assert_close(
            solved.data, torch.full((flow.grid.num_cells,), 3.0, dtype=DTYPE)
        )

    def test_equation_relaxation_blends_with_the_previous_field(
        self, flow: ShearFlow
    ) -> None:
        # alpha = 0.5: phi = alpha * 1.5 + (1 - alpha) * phi_old.
        field = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
        solved, _ = solve_transport(
            field,
            _decay_terms(flow, 2.0, 3.0),
            flow.phi(),
            _provider(0.5),
            {},
            equation_name=EquationName.TURBULENT_KINETIC_ENERGY,
            final=False,
            floor=0.0,
        )
        torch.testing.assert_close(
            solved.data,
            torch.full(
                (flow.grid.num_cells,), 0.5 * 1.5 + 0.5 * 1.0, dtype=DTYPE
            ),
        )

    def test_pinned_cells_keep_their_values(self, flow: ShearFlow) -> None:
        field = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
        cells = torch.tensor([0, 7], dtype=torch.long)
        values = torch.tensor([7.0, 9.0], dtype=DTYPE)
        solved, _ = solve_transport(
            field,
            _decay_terms(flow, 2.0, 3.0),
            flow.phi(),
            _provider(),
            {},
            equation_name=EquationName.TURBULENT_KINETIC_ENERGY,
            final=False,
            floor=0.0,
            fixed=(cells, values),
        )
        torch.testing.assert_close(solved.data[cells], values)
        others = torch.ones(flow.grid.num_cells, dtype=torch.bool)
        others[cells] = False
        torch.testing.assert_close(
            solved.data[others],
            torch.full((int(others.sum()),), 1.5, dtype=DTYPE),
        )

    def test_rebuild_forms_nut_and_the_effective_viscosity(
        self, flow: ShearFlow
    ) -> None:
        state = flow.state(k=2.0, epsilon=0.5, nu=1e-3)
        _, report = solve_transport(
            flow.scalar("k", 1.0, dimTurbulentKineticEnergy),
            _decay_terms(flow, 2.0, 3.0),
            flow.phi(),
            _provider(),
            {},
            equation_name=EquationName.TURBULENT_KINETIC_ENERGY,
            final=False,
            floor=0.0,
        )
        records = (SolveRecord(FieldName("k"), report),)
        rebuilt = rebuild_nut_state(
            K_EPSILON,
            state,
            flow.velocity(),
            flow.phi(),
            performances=records,
        )
        nut = CMU * 2.0**2 / 0.5
        assert rebuilt.nut is not None
        assert rebuilt.nu_eff is not None
        torch.testing.assert_close(
            rebuilt.nut.data,
            torch.full((flow.grid.num_cells,), nut, dtype=DTYPE),
        )
        torch.testing.assert_close(
            rebuilt.nu_eff.data,
            torch.full((flow.grid.num_cells,), nut + 1e-3, dtype=DTYPE),
        )
        assert rebuilt.nut.name == "nut"
        assert rebuilt.nu_eff.name == "nuEff"
        assert rebuilt.performances == records
        assert rebuilt.nu_eff.boundary is not None
        assert rebuilt.nu_eff.boundary.values is not None

    def test_rebuild_uses_the_supplied_fields_over_the_stored_ones(
        self, flow: ShearFlow
    ) -> None:
        state = flow.state(k=2.0, epsilon=0.5)
        new_k = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
        rebuilt = rebuild_nut_state(
            K_EPSILON, state, flow.velocity(), flow.phi(), k=new_k
        )
        assert rebuilt.k is new_k
        assert rebuilt.epsilon is state.epsilon
        assert rebuilt.nut is not None
        torch.testing.assert_close(
            rebuilt.nut.data,
            torch.full((flow.grid.num_cells,), CMU * 1.0 / 0.5, dtype=DTYPE),
        )

    def test_rebuild_keeps_the_patch_conditions_of_the_stored_nut(
        self, flow: ShearFlow
    ) -> None:
        template = flow.scalar("nut", 0.0, dimViscosity)
        state = TurbulenceState(
            flow.nu(),
            k=flow.scalar("k", 2.0, dimTurbulentKineticEnergy),
            epsilon=flow.scalar("epsilon", 0.5, dimTurbulentDissipationRate),
            nut=template,
        )
        rebuilt = rebuild_nut_state(
            K_EPSILON, state, flow.velocity(), flow.phi()
        )
        assert rebuilt.nut is not None
        assert rebuilt.nut.boundary is not None
        assert set(rebuilt.nut.boundary.patches) == set(flow.grid.patches)

    def test_lagged_nut_keeps_the_stored_values(self, flow: ShearFlow) -> None:
        stored = flow.scalar("nut", 0.123, dimViscosity)
        state = TurbulenceState(
            flow.nu(),
            k=flow.scalar("k", 2.0, dimTurbulentKineticEnergy),
            epsilon=flow.scalar("epsilon", 0.5, dimTurbulentDissipationRate),
            nut=stored,
        )
        nut = lagged_nut(
            K_EPSILON,
            state,
            flow.velocity(),
            flow.phi(),
            torch.zeros(flow.grid.num_cells, 3, 3, dtype=DTYPE),
            state.k,
            state.epsilon,
        )
        torch.testing.assert_close(nut.data, stored.data)

    def test_lagged_nut_is_recomputed_when_absent(
        self, flow: ShearFlow
    ) -> None:
        state = flow.state(k=2.0, epsilon=0.5)
        nut = lagged_nut(
            K_EPSILON,
            state,
            flow.velocity(),
            flow.phi(),
            torch.zeros(flow.grid.num_cells, 3, 3, dtype=DTYPE),
            state.k,
            state.epsilon,
        )
        torch.testing.assert_close(
            nut.data,
            torch.full((flow.grid.num_cells,), CMU * 4.0 / 0.5, dtype=DTYPE),
        )

    def test_stored_effective_viscosity_is_reused(
        self, flow: ShearFlow, schemes: FvDiscretization
    ) -> None:
        state = flow.state(k=2.0, epsilon=0.5)
        built = reuse_viscosity(
            K_EPSILON, state, flow.velocity(), flow.phi(), schemes
        )
        assert built.nu_eff is not None
        again = reuse_viscosity(
            K_EPSILON,
            replace(built, k=flow.scalar("k", 9.0, dimTurbulentKineticEnergy)),
            flow.velocity(),
            flow.phi(),
            schemes,
        )
        assert again.nu_eff is built.nu_eff
        assert again.nut is built.nut

    def test_first_call_builds_nut_from_the_closure(
        self, flow: ShearFlow, schemes: FvDiscretization
    ) -> None:
        built = reuse_viscosity(
            SMAGORINSKY,
            flow.state(),
            flow.velocity(2.0),
            flow.phi(),
            schemes,
        )
        assert built.nut is not None
        assert built.nu_eff is not None
        assert torch.all(built.nut.data > 0.0)
        torch.testing.assert_close(
            built.nu_eff.data, built.nut.data + flow.nu().data
        )
