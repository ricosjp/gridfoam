"""Potential flow on a slip channel and a 2-D source flow.

The source flow ``U = (x - x0) / |x - x0|**2`` with ``x0 = (-1, -1)``
is irrotational and divergence-free on the unit square, and its
Bernoulli pressure is ``p = -|U|**2 / 2``. Because ``grad(|U|**2)`` is
parallel to ``U``, the streamline projection of the Euler pressure
equation loses nothing, so ``-writep`` converges to that pressure.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from tests.helpers.cases import build_flow_case
from tests.helpers.fields import exact_patches
from tests.helpers.grids import immersed_plane_grid
from torch import Tensor

from gridfoam.algorithm import PotentialFlowSolver, potential_flow
from gridfoam.algorithm.potential import PotentialFlow
from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.flow import (
    InletOutletBC,
    PressureInletOutletVelocityBC,
)
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.operators.div import gauss_div
from gridfoam.meta.config import (
    FvSchemesConfig,
    KrylovSolverConfig,
    PotentialFlowConfig,
)
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.field_names import (
    PRESSURE,
    UNNAMED,
    VELOCITY,
    VELOCITY_POTENTIAL,
)
from gridfoam.runner.runner import Runner
from gridfoam.runner.simulation import Simulation
from gridfoam.utils.dimensions import dimVelocity, dimVelocityPotential

SOURCE = (-1.0, -1.0)
# Converged far below the discretization error of the 8 and 16 cell grids.
TIGHT_PCG = KrylovSolverConfig.model_validate(
    {
        "solver": "PCG",
        "preconditioner": "DIC",
        "tolerance": 1e-12,
        "relTol": 0.0,
        "maxIter": 2000,
    }
)
# -writep reads div(phi,U) and div(div(phi,U)); linear keeps second order.
EULER_SCHEMES = FvDiscretization(
    FvSchemesConfig.model_validate(
        {
            "gradSchemes": {"default": "Gauss linear"},
            "divSchemes": {
                "default": "none",
                "div(phi,U)": "Gauss linear",
                "div(div(phi,U))": "Gauss linear",
            },
            "laplacianSchemes": {"default": "Gauss linear orthogonal"},
            "interpolationSchemes": {"default": "linear"},
            "snGradSchemes": {"default": "orthogonal"},
        }
    )
)


def _source_velocity(points: Tensor) -> Tensor:
    offset = points.clone()
    offset[:, 0] -= SOURCE[0]
    offset[:, 1] -= SOURCE[1]
    offset[:, 2] = 0.0
    return offset / offset.square().sum(dim=1, keepdim=True)


def _source_pressure(points: Tensor) -> Tensor:
    return -0.5 * _source_velocity(points).square().sum(dim=1)


def _source_face_velocity(points: Tensor) -> Tensor:
    """Integrate normal velocity on each face of a uniform unit-square side."""
    velocity = _source_velocity(points)
    # The integral of a / (a² + t²) over a face is its subtended angle.
    # Midpoint samples leave a net flux on this all-Neumann problem.
    axis = 0 if torch.all(points[:, 0] == points[0, 0]) else 1
    a = points[:, axis] - SOURCE[axis]
    t = points[:, 1 - axis] - SOURCE[1 - axis]
    h = 1.0 / len(points)
    velocity[:, axis] = (
        torch.atan2(t + h / 2, a) - torch.atan2(t - h / 2, a)
    ) / h
    return velocity


def _source_flow(case: Simulation) -> PotentialFlow:
    """``-writep`` with the exact ``U`` and ``p`` on the four sides.

    ``Phi`` is zero-gradient everywhere and pinned in cell 0.
    """
    velocity = case.fields[VELOCITY]
    pressure = case.fields[PRESSURE]
    potential = CellField.zeros(
        velocity.grid,
        dimVelocityPotential,
        name=VELOCITY_POTENTIAL,
        boundary_conditions=exact_patches(pressure, None),
    )
    return potential_flow(
        velocity.with_boundary_conditions(
            exact_patches(velocity, _source_face_velocity)
        ),
        EULER_SCHEMES,
        TIGHT_PCG,
        PotentialFlowConfig(PhiRefCell=0, PhiRefValue=0.0),
        pressure=pressure.with_boundary_conditions(
            exact_patches(pressure, _source_pressure)
        ),
        potential=potential,
        write_pressure=True,
    )


def _mean_error(computed: Tensor, exact: Tensor) -> float:
    return float((computed - exact).abs().mean())


class TestNumerics:
    """The potential solve returns the uniform flow of a straight channel."""

    @pytest.mark.parametrize("fixed_potential", [False, True])
    def test_explicit_potential_controls_flux_balance(
        self, case: Simulation, fixed_potential: bool
    ) -> None:
        velocity = case.fields[VELOCITY]
        velocity = correct_boundary(velocity.with_data(0.4 * velocity.data))
        pressure = case.fields[PRESSURE]
        free = exact_patches(pressure, None)
        potential_bc = free.copy()
        if fixed_potential:
            # A fixed potential can absorb flow at an initially stagnant exit.
            potential_bc[Patch.X_PLUS] = DirichletBC(
                velocity.data.new_zeros(())
            )
            pressure = pressure.with_boundary_conditions(free)
        potential = CellField.zeros(
            velocity.grid,
            dimVelocityPotential,
            boundary_conditions=potential_bc,
        )
        result = potential_flow(
            velocity,
            EULER_SCHEMES,
            TIGHT_PCG,
            PotentialFlowConfig(PhiRefCell=0, PhiRefValue=0.0),
            pressure=pressure,
            potential=potential,
            initialize_boundary=fixed_potential,
        )
        assert result.performances[0].converged
        assert gauss_div(velocity.grid, result.phi).abs().max() < 1e-10

    @pytest.mark.parametrize("reverse", [False, True])
    def test_explicit_mixed_potential_and_euler_pressure(
        self, case: Simulation, reverse: bool
    ) -> None:
        velocity = case.fields[VELOCITY]
        inlet = Patch.X_MINUS
        if reverse:
            # Start with two outlets. Balancing flips the adjustable end
            # to inflow, where it supplies the only potential reference.
            assert velocity.boundary is not None
            patches_u = dict(velocity.boundary.patches)
            patches_u[Patch.X_MINUS] = DirichletBC(
                velocity.data.new_tensor([-1.0, 0.0, 0.0])
            )
            velocity = correct_boundary(
                velocity.with_boundary_conditions(patches_u)
            )
            inlet = Patch.X_PLUS
        pressure = case.fields[PRESSURE]
        patches = exact_patches(pressure, None)
        patches[inlet] = InletOutletBC(torch.tensor(3.0))
        potential = CellField.zeros(
            velocity.grid, dimVelocityPotential, boundary_conditions=patches
        )
        result = potential_flow(
            velocity,
            EULER_SCHEMES,
            TIGHT_PCG,
            PotentialFlowConfig(),
            pressure=pressure.with_boundary_conditions(patches),
            potential=potential,
            write_pressure=True,
        )
        # Internal flux starts at zero. A unit slope restores unit speed
        # while the inlet fixes the first row at 3.
        x = velocity.grid.cell_centers[:, 0]
        downstream = x.max() - x if reverse else x - x.min()
        torch.testing.assert_close(result.potential.data, 3.0 - downstream)
        expected = torch.full_like(result.pressure.data, 3.0)
        torch.testing.assert_close(result.pressure.data, expected)

    def test_two_closed_regions_have_independent_potential_levels(
        self, tmp_path: Path
    ) -> None:
        grid = immersed_plane_grid(tmp_path, 8, 0.30)
        velocity = CellField.zeros(
            grid,
            dimVelocity,
            (3,),
            name=VELOCITY,
            boundary_conditions={
                name: DirichletBC(torch.zeros(3, dtype=grid.dtype))
                for name in grid.patches
            },
        )
        solution = potential_flow(
            velocity,
            EULER_SCHEMES,
            TIGHT_PCG,
            PotentialFlowConfig(PhiRefCell=0, PhiRefValue=2.0),
            initialize_boundary=True,
        )
        x = grid.cell_centers[:, 0]
        expected = 2.0 * ((x < 0.5) == (x[0] < 0.5)).to(grid.dtype)
        torch.testing.assert_close(solution.potential.data, expected)
        torch.testing.assert_close(
            solution.phi.single, torch.zeros_like(solution.phi.single)
        )

    def test_flux_is_divergence_free(self, case: Simulation) -> None:
        """``div(phi)`` vanishes to the solver tolerance in every cell."""
        result = potential_flow(
            case.fields[VELOCITY],
            case.scheme,
            case.solution.solver(PRESSURE),
            PotentialFlowConfig(),
            pressure=case.fields[PRESSURE],
        )
        divergence = gauss_div(result.phi.grid, result.phi)
        assert torch.isfinite(result.phi.single).all()
        assert torch.isfinite(divergence).all()
        assert divergence.abs().max() < 1e-8
        assert float(result.continuity_error) < 1e-8
        assert float(result.velocity_error) < 1e-8

    def test_unnamed_pressure_and_potential_receive_case_names(
        self, case: Simulation
    ) -> None:
        velocity = case.fields[VELOCITY]
        solver = case.solution.solver(PRESSURE)
        config = PotentialFlowConfig()
        pressure = case.fields[PRESSURE]
        initial = potential_flow(
            velocity, case.scheme, solver, config, pressure=pressure
        )
        result = potential_flow(
            velocity,
            case.scheme,
            solver,
            config,
            pressure=pressure.with_name(UNNAMED),
            potential=initial.potential.with_name(UNNAMED),
        )
        assert result.pressure.name == PRESSURE
        assert result.potential.name == VELOCITY_POTENTIAL
        torch.testing.assert_close(result.phi.single, initial.phi.single)

    def test_velocity_is_uniform_inflow(self, case: Simulation) -> None:
        """Slip walls leave the irrotational solution at ``U = (1, 0, 0)``.

        The internal velocity is zeroed before the solve, so recovering the
        inflow everywhere shows that ``Phi`` was solved and reconstructed
        from its gradient.
        """
        solver = PotentialFlowSolver(
            case.scheme,
            case.solution.solver(PRESSURE),
            PotentialFlowConfig(),
        )
        result = solver.initialize(
            case.fields[VELOCITY], pressure=case.fields[PRESSURE]
        )
        expected = torch.zeros_like(result.velocity.data)
        expected[:, 0] = 1.0
        torch.testing.assert_close(
            result.velocity.data, expected, rtol=0.0, atol=1e-7
        )
        assert torch.isfinite(result.potential.data).all()
        assert len(result.performances) >= 1

    def test_euler_pressure_converges_to_bernoulli_at_second_order(
        self, tmp_path: Path
    ) -> None:
        """Halving the spacing cuts the mean ``U`` and ``p`` errors by ``4``.

        The lower bound of ``1.8`` allows for the boundary cells, whose
        zero-gradient convection carrier is only first-order accurate.
        """
        errors: dict[str, list[float]] = {"U": [], "p": []}
        for n in (8, 16):
            case = Runner.from_config(
                build_flow_case(tmp_path, resolution=(n, n, 1))
            ).prepare()
            result = _source_flow(case)
            assert result.continuity_error < 1e-10
            centers = case.mesh.grid.cell_centers
            errors["U"].append(
                _mean_error(
                    result.velocity.data[:, :2],
                    _source_velocity(centers)[:, :2],
                )
            )
            errors["p"].append(
                _mean_error(result.pressure.data, _source_pressure(centers))
            )
            assert len(result.performances) == 2
        for name, (coarse, fine) in errors.items():
            assert math.log2(coarse / fine) > 1.8, name

    def test_pressure_solver_solves_the_euler_pressure(
        self, case: Simulation
    ) -> None:
        """``pressure_solver`` replaces ``solver`` for ``p`` only."""
        result = potential_flow(
            case.fields[VELOCITY],
            EULER_SCHEMES,
            case.solution.solver(PRESSURE),
            PotentialFlowConfig(),
            pressure=case.fields[PRESSURE],
            write_pressure=True,
            pressure_solver=case.solution.solver(VELOCITY),
        )
        assert [run.solver for run in result.performances] == [
            "PCG",
            "PBiCGStab",
        ]

    def test_uniform_flow_has_uniform_euler_pressure(
        self, case: Simulation
    ) -> None:
        """No convective acceleration leaves ``p`` at the outlet value 0."""
        result = potential_flow(
            case.fields[VELOCITY],
            EULER_SCHEMES,
            case.solution.solver(PRESSURE),
            PotentialFlowConfig(),
            pressure=case.fields[PRESSURE],
            write_pressure=True,
        )
        torch.testing.assert_close(
            result.pressure.data,
            torch.zeros_like(result.pressure.data),
            rtol=0.0,
            atol=1e-10,
        )

    def test_inferred_pressure_inverts_the_velocity_patch_types(
        self, case: Simulation
    ) -> None:
        """A patch that fixes ``U`` gets zero-gradient ``p``, others ``0``.

        The mixed walls retain their static classification so only the
        outlet is free. ``Phi`` then copies the ``p`` types: fixed where
        ``p`` is fixed, zero-gradient elsewhere.
        """
        velocity = case.fields[VELOCITY]
        assert velocity.boundary is not None
        inflow = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
        walls = {
            Patch.Y_MINUS: InletOutletBC(inflow),
            Patch.Y_PLUS: PressureInletOutletVelocityBC(),
        }
        velocity = velocity.with_boundary_conditions(
            {**velocity.boundary.patches, **walls}
        )
        result = potential_flow(
            velocity,
            case.scheme,
            case.solution.solver(PRESSURE),
            PotentialFlowConfig(),
        )
        assert result.pressure.name == PRESSURE
        assert result.potential.name == VELOCITY_POTENTIAL
        free = (Patch.X_PLUS,)
        for field in (result.pressure, result.potential):
            assert field.boundary is not None
            for patch in (Patch.X_MINUS, Patch.X_PLUS, *walls):
                condition = field.boundary.patches[patch]
                expected = DirichletBC if patch in free else ZeroGradientBC
                assert isinstance(condition, expected), (field.name, patch)

    def test_inferred_conditions_keep_empty_patches(
        self, case: Simulation
    ) -> None:
        """Inferred ``p`` and ``Phi`` keep ``empty`` like OpenFOAM does.

        With fixed-velocity walls the inferred potential problem is the
        same as the explicit one, so the uniform inflow is recovered.
        """
        velocity = case.fields[VELOCITY]
        assert velocity.boundary is not None
        inflow = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
        velocity = velocity.with_boundary_conditions(
            {
                **velocity.boundary.patches,
                Patch.Y_MINUS: DirichletBC(inflow),
                Patch.Y_PLUS: DirichletBC(inflow),
            }
        )
        result = potential_flow(
            velocity,
            case.scheme,
            case.solution.solver(PRESSURE),
            PotentialFlowConfig(),
        )
        assert result.pressure.boundary is not None
        for patch in (Patch.Z_MINUS, Patch.Z_PLUS):
            assert isinstance(result.pressure.boundary.patches[patch], EmptyBC)
        expected = torch.zeros_like(result.velocity.data)
        expected[:, 0] = 1.0
        torch.testing.assert_close(
            result.velocity.data, expected, rtol=0.0, atol=1e-7
        )


class TestErrorHandling:
    """Inputs that the potential solver rejects."""

    def test_fixed_inflow_without_exit_requires_a_free_flux(
        self, case: Simulation
    ) -> None:
        pressure = case.fields[PRESSURE]
        potential = CellField.zeros(
            pressure.grid,
            dimVelocityPotential,
            boundary_conditions=exact_patches(pressure, None),
        )
        with pytest.raises(ValueError, match="continuity error"):
            potential_flow(
                case.fields[VELOCITY],
                EULER_SCHEMES,
                TIGHT_PCG,
                PotentialFlowConfig(PhiRefCell=0, PhiRefValue=0.0),
                pressure=pressure,
                potential=potential,
                initialize_boundary=True,
            )

    def test_pressure_without_boundary_cannot_seed_the_potential(
        self, case: Simulation
    ) -> None:
        """``Phi`` types are inferred from ``p``, which needs its patches."""
        pressure = case.fields[PRESSURE].with_boundary_conditions({})
        with pytest.raises(ValueError, match="no boundary conditions"):
            potential_flow(
                case.fields[VELOCITY],
                case.scheme,
                case.solution.solver(PRESSURE),
                PotentialFlowConfig(),
                pressure=pressure,
            )

    def test_scalar_velocity_is_rejected(self, case: Simulation) -> None:
        with pytest.raises(ValueError, match="component shape"):
            potential_flow(
                case.fields[PRESSURE],
                case.scheme,
                case.solution.solver(PRESSURE),
                PotentialFlowConfig(),
            )
