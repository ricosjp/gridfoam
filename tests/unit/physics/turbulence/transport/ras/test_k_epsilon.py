"""Standard and realizable k-epsilon transport."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
import torch
from pydantic import TypeAdapter
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import make_grid
from torch import Tensor

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config.property import (
    KEpsilonTurbulence,
    RealizableKETurbulence,
    TurbulenceConfig,
)
from gridfoam.physics.turbulence.closure import turbulent_viscosity
from gridfoam.physics.turbulence.state import store_old_time
from gridfoam.physics.turbulence.transport.ras.k_epsilon import (
    KEpsilonTransport,
    RealizableTransport,
)
from gridfoam.utils.dimensions import dimViscosity

if TYPE_CHECKING:
    from tests.unit.physics.turbulence.conftest import ShearFlow

DTYPE = torch.float64
ADAPTER: TypeAdapter[TurbulenceConfig] = TypeAdapter(TurbulenceConfig)
STANDARD = ADAPTER.validate_python(
    {"simulationType": "RAS", "model": "kEpsilon"}
)
REALIZABLE = ADAPTER.validate_python(
    {"simulationType": "RAS", "model": "realizableKE"}
)
K0, EPS0, RATE, NU = 1.5, 0.8, 2.0, 1e-3


def _uniform(grid: object, value: float) -> Tensor:
    return torch.full((grid.num_cells,), value, dtype=DTYPE)  # type: ignore[attr-defined]


def _shear_gradient(cells: int, rate: float) -> Tensor:
    gradient = torch.zeros(cells, 3, 3, dtype=DTYPE)
    gradient[:, 0, 1] = rate
    return gradient


def _standard(
    schemes: FvDiscretization, solution: SolverProvider
) -> KEpsilonTransport:
    assert isinstance(STANDARD, KEpsilonTurbulence)
    return KEpsilonTransport(STANDARD, schemes, solution)


def _realizable(
    schemes: FvDiscretization, solution: SolverProvider
) -> RealizableTransport:
    assert isinstance(REALIZABLE, RealizableKETurbulence)
    return RealizableTransport(REALIZABLE, schemes, solution)


class TestErrorHandling:
    @pytest.mark.parametrize("name", ["k", "epsilon"])
    def test_both_transported_fields_are_required(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
        name: str,
    ) -> None:
        fields = {"k": K0, "epsilon": EPS0}
        del fields[name]
        state = flow.state(**fields)
        for model in (
            _standard(schemes, solution),
            _realizable(schemes, solution),
        ):
            with pytest.raises(ValueError, match=f"{name} must be a scalar"):
                model.correct(flow.velocity(), flow.phi(), state)

    def test_fields_must_be_named_as_the_equations_expect(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        state = flow.state(k=K0, epsilon=EPS0)
        wrong = replace(state, k=state.epsilon)
        with pytest.raises(ValueError, match="k requires the field name k"):
            _standard(schemes, solution).correct(
                flow.velocity(), flow.phi(), wrong
            )


class TestNumerics:
    def test_standard_model_in_homogeneous_shear(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        # Uniform fields and no flux: each equation is an Sp = source balance.
        #   epsilon_new = C1 G / C2 with G = nut S^2 and nut = Cmu k^2/eps
        #   k_new = G k / epsilon_new
        model = STANDARD
        assert isinstance(model, KEpsilonTurbulence)
        nut = model.Cmu * K0**2 / EPS0
        generation = nut * RATE**2
        eps_new = model.C1 * generation / model.C2
        k_new = generation * K0 / eps_new
        out = _standard(schemes, solution).correct(
            flow.velocity(RATE), flow.phi(), flow.state(k=K0, epsilon=EPS0)
        )
        assert out.k is not None
        assert out.epsilon is not None
        grid = flow.grid
        torch.testing.assert_close(out.epsilon.data, _uniform(grid, eps_new))
        torch.testing.assert_close(out.k.data, _uniform(grid, k_new))

    def test_standard_model_rebuilds_the_eddy_viscosity(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        out = _standard(schemes, solution).correct(
            flow.velocity(RATE), flow.phi(), flow.state(k=K0, epsilon=NU)
        )
        assert out.k is not None
        assert out.epsilon is not None
        assert out.nut is not None
        assert out.nu_eff is not None
        torch.testing.assert_close(
            out.nut.data, 0.09 * out.k.data**2 / out.epsilon.data
        )
        torch.testing.assert_close(
            out.nu_eff.data, out.nut.data + flow.nu().data
        )

    def test_solve_records_follow_the_solve_order(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        for model in (
            _standard(schemes, solution),
            _realizable(schemes, solution),
        ):
            out = model.correct(
                flow.velocity(RATE), flow.phi(), flow.state(k=K0, epsilon=EPS0)
            )
            assert [record.name for record in out.performances] == [
                "epsilon",
                "k",
            ]
            assert all(
                record.performance.converged for record in out.performances
            )

    def test_the_stored_eddy_viscosity_drives_both_productions(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        # A stored nut replaces Cmu k^2 / eps in G = nut S^2, and the
        # epsilon source is C1 G epsilon / k with that same G
        # (OpenFOAM kEpsilon::correct).
        assert isinstance(STANDARD, KEpsilonTurbulence)
        state = replace(
            flow.state(k=K0, epsilon=EPS0),
            nut=flow.scalar("nut", 0.5, dimViscosity),
        )
        out = _standard(schemes, solution).correct(
            flow.velocity(RATE), flow.phi(), state
        )
        generation = 0.5 * RATE**2
        eps_new = STANDARD.C1 * generation / STANDARD.C2
        k_new = generation * K0 / eps_new
        assert out.epsilon is not None
        assert out.k is not None
        torch.testing.assert_close(
            out.epsilon.data, _uniform(flow.grid, eps_new)
        )
        torch.testing.assert_close(out.k.data, _uniform(flow.grid, k_new))

    def test_nonpositive_values_are_bounded_before_the_solve(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        out = _standard(schemes, solution).correct(
            flow.velocity(RATE), flow.phi(), flow.state(k=0.0, epsilon=0.0)
        )
        assert out.k is not None
        assert out.epsilon is not None
        assert torch.all(out.k.data > 0.0)
        assert torch.all(out.epsilon.data > 0.0)
        assert torch.isfinite(out.k.data).all()

    def test_transient_step_mixes_in_the_old_fields(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        # Euler: (eps_new - eps_old)/dt + c eps_new = s, so
        #   eps_new = (eps_old/dt + s) / (1/dt + c), with s = C1 G / ...
        dt = 0.05
        assert isinstance(STANDARD, KEpsilonTurbulence)
        nut = STANDARD.Cmu * K0**2 / EPS0
        generation = nut * RATE**2
        source = STANDARD.C1 * generation * EPS0 / K0
        sink = STANDARD.C2 * EPS0 / K0
        eps_new = (EPS0 / dt + source) / (1.0 / dt + sink)
        k_new = (K0 / dt + generation) / (1.0 / dt + eps_new / K0)
        state = store_old_time(flow.state(k=K0, epsilon=EPS0), dt, schemes)
        out = _standard(schemes, solution).correct(
            flow.velocity(RATE), flow.phi(), state, dt=dt
        )
        assert out.epsilon is not None
        assert out.k is not None
        torch.testing.assert_close(
            out.epsilon.data, _uniform(flow.grid, eps_new)
        )
        torch.testing.assert_close(out.k.data, _uniform(flow.grid, k_new))

    def test_realizable_model_in_homogeneous_shear(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        # |S| = rate, eta = |S| k / eps, C1 = max(eta / (5 + eta), 0.43),
        # eps_new = C1 |S| (k + sqrt(nu eps)) / C2.
        model = REALIZABLE
        assert isinstance(model, RealizableKETurbulence)
        eta = RATE * K0 / EPS0
        c1 = max(eta / (5.0 + eta), 0.43)
        eps_new = c1 * RATE * (K0 + math.sqrt(NU * EPS0)) / model.C2
        state = flow.state(k=K0, epsilon=EPS0)
        velocity, phi = flow.velocity(RATE), flow.phi()
        nut = turbulent_viscosity(
            model,
            state.nu,
            k=state.k,
            epsilon=state.epsilon,
            gradient=_shear_gradient(flow.grid.num_cells, RATE),
        )
        k_new = nut.data[0] * RATE**2 * K0 / eps_new
        out = _realizable(schemes, solution).correct(velocity, phi, state)
        assert out.epsilon is not None
        assert out.k is not None
        torch.testing.assert_close(
            out.epsilon.data, _uniform(flow.grid, eps_new)
        )
        torch.testing.assert_close(
            out.k.data, _uniform(flow.grid, float(k_new))
        )

    @pytest.mark.parametrize(
        ("rate", "c1"), [(0.1, 0.43), (10.0, 18.75 / 23.75)]
    )
    def test_realizable_strain_factor_limits(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
        rate: float,
        c1: float,
    ) -> None:
        # C1 = max(eta / (5 + eta), 0.43) with eta = rate k / eps = 1.875 rate.
        out = _realizable(schemes, solution).correct(
            flow.velocity(rate), flow.phi(), flow.state(k=K0, epsilon=EPS0)
        )
        assert isinstance(REALIZABLE, RealizableKETurbulence)
        expected = c1 * rate * (K0 + math.sqrt(NU * EPS0)) / REALIZABLE.C2
        assert out.epsilon is not None
        torch.testing.assert_close(
            out.epsilon.data, _uniform(flow.grid, expected)
        )

    def test_momentum_viscosity_is_built_once(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        for model in (
            _standard(schemes, solution),
            _realizable(schemes, solution),
        ):
            first = model.momentum_viscosity(
                flow.state(k=K0, epsilon=EPS0), flow.velocity(RATE), flow.phi()
            )
            assert first.nut is not None
            assert first.nu_eff is not None
            again = model.momentum_viscosity(
                first, flow.velocity(9.0), flow.phi()
            )
            assert again is first

    @pytest.mark.gpu
    def test_standard_step_matches_cuda(
        self,
        flow_on: Callable[[AxisProjectedGrid], ShearFlow],
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        def run(grid: AxisProjectedGrid) -> Tensor:
            flow = flow_on(grid)
            out = _standard(schemes, solution).correct(
                flow.velocity(RATE), flow.phi(), flow.state(k=K0, epsilon=EPS0)
            )
            assert out.k is not None
            assert out.epsilon is not None
            return torch.stack([out.k.data, out.epsilon.data])

        assert_matches_cuda(run, make_grid())
