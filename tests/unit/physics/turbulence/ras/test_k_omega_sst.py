"""Menter k-omega SST: blending, eddy viscosity and one correction."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from pydantic import TypeAdapter
from torch import Tensor

from gridfoam.equation.context import SolverContext
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config.property import KOmegaSSTTurbulence, TurbulenceConfig
from gridfoam.meta.field_names import OMEGA, K
from gridfoam.physics.turbulence.factory import make_turbulence
from gridfoam.physics.turbulence.interfaces import ITurbulenceModel
from gridfoam.physics.turbulence.ras.k_omega_sst import (
    blending_f1,
    blending_f23,
    floored_distance,
    strain_rate,
)

if TYPE_CHECKING:
    from tests.unit.physics.turbulence.conftest import ShearFlow

DTYPE = torch.float64
ADAPTER: TypeAdapter[TurbulenceConfig] = TypeAdapter(TurbulenceConfig)
SST = ADAPTER.validate_python({"simulationType": "RAS", "model": "kOmegaSST"})
assert isinstance(SST, KOmegaSSTTurbulence)
# OMEGA0 keeps GbyNu0 = RATE^2 below the limiter c1 betaStar omega^2.
K0, OMEGA0, RATE, NU = 1.5, 5.0, 2.0, 1e-3
FAR = 1.0e6


def _model(
    schemes: FvDiscretization, solution: SolverProvider
) -> ITurbulenceModel:
    return make_turbulence(SST, SolverContext(schemes, solution))


def _full(cells: int, value: float) -> Tensor:
    return torch.full((cells,), value, dtype=DTYPE)


class TestErrorHandling:
    @pytest.mark.parametrize("name", ["k", "omega"])
    def test_both_transported_fields_are_required(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
        name: str,
    ) -> None:
        fields = {"k": K0, "omega": OMEGA0}
        del fields[name]
        state = flow.state(**fields, distance=FAR)
        with pytest.raises(ValueError, match=f"{name} must be a scalar"):
            _model(schemes, solution).correct(
                flow.velocity(), flow.phi(), state
            )

    def test_wall_distance_is_required(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        state = flow.state(k=K0, omega=OMEGA0)
        with pytest.raises(ValueError, match="requires the wall distance"):
            _model(schemes, solution).correct(
                flow.velocity(RATE), flow.phi(), state
            )


class TestBlending:
    def test_f1_is_one_near_the_wall_and_zero_far_away(self) -> None:
        k, omega, nu = _full(2, K0), _full(2, OMEGA0), _full(2, NU)
        distance = torch.tensor([1e-4, FAR], dtype=DTYPE)
        f1 = blending_f1(
            SST, k, omega, nu, distance, torch.zeros(2, dtype=DTYPE)
        )
        torch.testing.assert_close(f1, torch.tensor([1.0, 0.0], dtype=DTYPE))

    def test_f2_is_one_near_the_wall_and_zero_far_away(self) -> None:
        k, omega, nu = _full(2, K0), _full(2, OMEGA0), _full(2, NU)
        distance = torch.tensor([1e-4, FAR], dtype=DTYPE)
        f2 = blending_f23(SST, k, omega, nu, distance)
        torch.testing.assert_close(f2, torch.tensor([1.0, 0.0], dtype=DTYPE))

    def test_f3_switches_off_the_wall_limiter_next_to_the_wall(self) -> None:
        rough = SST.model_copy(update={"f3": True})
        k, omega, nu = _full(1, K0), _full(1, OMEGA0), _full(1, NU)
        near = torch.tensor([1e-4], dtype=DTYPE)
        assert float(blending_f23(rough, k, omega, nu, near)[0]) < 1e-12

    def test_cross_diffusion_pulls_f1_towards_k_epsilon(self) -> None:
        # Positive CDkOmega lowers the outer bound 4 sigma2 k / (CD y^2).
        k, omega, nu = _full(2, K0), _full(2, OMEGA0), _full(2, NU)
        distance = _full(2, 0.5)
        cross = torch.tensor([0.0, 1e3], dtype=DTYPE)
        f1 = blending_f1(SST, k, omega, nu, distance, cross)
        assert float(f1[1]) < float(f1[0])


class TestDistanceFloor:
    def test_a_centre_on_the_wall_keeps_finite_gradients(
        self, flow: ShearFlow
    ) -> None:
        nu = flow.nu(NU)
        raw = torch.zeros(flow.grid.num_cells, dtype=DTYPE)
        distance = floored_distance(raw, nu)
        assert bool((distance > 0).all())
        k = _full(flow.grid.num_cells, K0).requires_grad_()
        omega = _full(flow.grid.num_cells, OMEGA0).requires_grad_()
        cross = torch.zeros(flow.grid.num_cells, dtype=DTYPE)
        total = blending_f1(SST, k, omega, nu.data, distance, cross).sum()
        total = total + blending_f23(SST, k, omega, nu.data, distance).sum()
        total.backward()
        assert k.grad is not None and omega.grad is not None
        assert bool(torch.isfinite(k.grad).all())
        assert bool(torch.isfinite(omega.grad).all())

    def test_strain_rate_has_a_finite_slope_at_rest(self) -> None:
        gradient = torch.zeros(1, 3, 3, dtype=DTYPE, requires_grad=True)
        strain_rate(gradient).sum().backward()
        assert gradient.grad is not None
        assert bool(torch.isfinite(gradient.grad).all())


class TestNumerics:
    def test_far_from_walls_in_homogeneous_shear(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        # Uniform fields and no flux, far from walls: F1 = F2 = 0, so the
        # outer coefficients apply and nut = k / omega. Each equation is an
        # Sp = source balance:
        #   omega_new = gamma2 S^2 / (beta2 omega0)
        #   k_new = nut S^2 / (betaStar omega_new)
        cells = flow.grid.num_cells
        out = _model(schemes, solution).correct(
            flow.velocity(RATE),
            flow.phi(),
            flow.state(k=K0, omega=OMEGA0, distance=FAR),
        )
        omega_new = SST.gamma2 * RATE**2 / (SST.beta2 * OMEGA0)
        generation = K0 / OMEGA0 * RATE**2
        k_new = generation / (SST.beta_star * omega_new)
        torch.testing.assert_close(
            out.transported[OMEGA].data, _full(cells, omega_new)
        )
        torch.testing.assert_close(out.transported[K].data, _full(cells, k_new))

    def test_the_eddy_viscosity_is_limited_by_the_strain(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        out = _model(schemes, solution).correct(
            flow.velocity(RATE),
            flow.phi(),
            flow.state(k=K0, omega=OMEGA0, distance=0.05),
        )
        assert out.nut is not None and out.nu_eff is not None
        k = out.transported[K].data
        omega = out.transported[OMEGA].data
        nu = flow.nu(NU).data
        distance = _full(flow.grid.num_cells, 0.05)
        f2 = blending_f23(SST, k, omega, nu, distance)
        expected = SST.a1 * k / torch.maximum(SST.a1 * omega, f2 * RATE)
        torch.testing.assert_close(out.nut.data, expected)
        torch.testing.assert_close(out.nu_eff.data, out.nut.data + nu)

    def test_solve_records_follow_the_solve_order(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        out = _model(schemes, solution).correct(
            flow.velocity(RATE),
            flow.phi(),
            flow.state(k=K0, omega=OMEGA0, distance=FAR),
        )
        assert [record.name for record in out.performances] == ["omega", "k"]
        assert all(record.performance.converged for record in out.performances)

    def test_nonpositive_values_are_bounded_before_the_solve(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        out = _model(schemes, solution).correct(
            flow.velocity(RATE),
            flow.phi(),
            flow.state(k=0.0, omega=0.0, distance=FAR),
        )
        for name in (K, OMEGA):
            data = out.transported[name].data
            assert bool((data > 0.0).all())
            assert bool(torch.isfinite(data).all())
