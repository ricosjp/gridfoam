"""Standard and realizable k-epsilon transport and eddy viscosity."""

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

from gridfoam.core.fields import CellField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.equation.context import SolverContext, TimeLevel
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config.property import (
    KEpsilonTurbulence,
    RealizableKETurbulence,
    TurbulenceConfig,
)
from gridfoam.meta.field_names import EPSILON, FieldName, K
from gridfoam.physics.turbulence.factory import make_turbulence
from gridfoam.physics.turbulence.interfaces import (
    IEddyViscosity,
    ITurbulenceModel,
    NutInputs,
)
from gridfoam.physics.turbulence.ras.k_epsilon import (
    KEpsilonEddyViscosity,
    RealizableEddyViscosity,
)
from gridfoam.physics.turbulence.registry import turbulent_viscosity
from gridfoam.physics.turbulence.state import store_old_time
from gridfoam.utils.dimensions import (
    DimensionMismatchError,
    dimless,
    dimTurbulentDissipationRate,
    dimTurbulentKineticEnergy,
    dimViscosity,
)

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


def _standard_eddy(**coefficients: object) -> KEpsilonEddyViscosity:
    return KEpsilonEddyViscosity(
        KEpsilonTurbulence.model_validate(
            {"simulationType": "RAS", "model": "kEpsilon", **coefficients}
        )
    )


def _realizable_eddy(**coefficients: object) -> RealizableEddyViscosity:
    return RealizableEddyViscosity(
        RealizableKETurbulence.model_validate(
            {"simulationType": "RAS", "model": "realizableKE", **coefficients}
        )
    )


def _nut_inputs(
    grid: IGrid,
    k: float | Tensor | None,
    epsilon: float | Tensor | None,
    gradient: Tensor | None = None,
) -> NutInputs:
    """``k`` and ``epsilon`` as uniform or per-cell fields, ``None`` omits."""
    fields = {
        K: (k, dimTurbulentKineticEnergy),
        EPSILON: (epsilon, dimTurbulentDissipationRate),
    }
    transported: dict[FieldName, CellField] = {}
    for name, (value, dimension) in fields.items():
        if value is None:
            continue
        data = (
            value
            if isinstance(value, Tensor)
            else torch.full(
                (grid.num_cells,), value, dtype=DTYPE, device=grid.device
            )
        )
        field = CellField.uniform(grid, 0.0, dimension, name=name)
        transported[name] = field.with_data(data)
    nu = CellField.uniform(grid, NU, dimViscosity, name=FieldName("nu"))
    return NutInputs(nu, transported, gradient=gradient)


def _standard(
    schemes: FvDiscretization, solution: SolverProvider
) -> ITurbulenceModel:
    return make_turbulence(STANDARD, SolverContext(schemes, solution))


def _realizable(
    schemes: FvDiscretization, solution: SolverProvider
) -> ITurbulenceModel:
    return make_turbulence(REALIZABLE, SolverContext(schemes, solution))


class TestErrorHandling:
    @pytest.mark.parametrize("name", ["k", "epsilon"])
    def test_missing_transported_field_is_rejected(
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

    def test_field_stored_under_another_name_is_rejected(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        state = flow.state(k=K0, epsilon=EPS0)
        epsilon = state.get(EPSILON)
        assert epsilon is not None
        wrong = state.with_transported({K: epsilon})
        with pytest.raises(ValueError, match="k requires the field name k"):
            _standard(schemes, solution).correct(
                flow.velocity(), flow.phi(), wrong
            )

    @pytest.mark.parametrize("name", ["k", "epsilon"])
    @pytest.mark.parametrize(
        "eddy", [_standard_eddy(), _realizable_eddy()], ids=["kEpsilon", "RKE"]
    )
    def test_eddy_viscosity_without_a_transported_field_is_rejected(
        self, eddy: IEddyViscosity, name: str
    ) -> None:
        grid = make_grid()
        values: dict[str, float | None] = {"k": 1.0, "epsilon": 1.0}
        values[name] = None
        gradient = _shear_gradient(grid.num_cells, 1.0)
        inputs = _nut_inputs(grid, values["k"], values["epsilon"], gradient)
        with pytest.raises(ValueError, match=f"requires {name}"):
            eddy.evaluate(inputs)

    @pytest.mark.parametrize("name", [K, EPSILON])
    def test_eddy_viscosity_of_a_dimensionless_field_is_rejected(
        self, name: FieldName
    ) -> None:
        inputs = _nut_inputs(make_grid(), 1.0, 1.0)
        wrong = inputs.transported[name].with_dimension(dimless)
        inputs = replace(
            inputs, transported={**inputs.transported, name: wrong}
        )
        with pytest.raises(DimensionMismatchError, match=name):
            _standard_eddy().evaluate(inputs)

    def test_realizable_eddy_viscosity_without_gradient_is_rejected(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="requires grad"):
            _realizable_eddy().evaluate(_nut_inputs(make_grid(), 1.0, 1.0))


class TestNumerics:
    @pytest.mark.parametrize(
        ("k", "epsilon", "cmu"),
        [(1.0, 1.0, 0.09), (0.5, 2.0, 0.09), (3.0, 0.7, 0.1)],
    )
    def test_standard_viscosity_is_cmu_k_squared_over_epsilon(
        self, k: float, epsilon: float, cmu: float
    ) -> None:
        grid = make_grid()
        nut = _standard_eddy(Cmu=cmu).evaluate(_nut_inputs(grid, k, epsilon))
        torch.testing.assert_close(nut, _uniform(grid, cmu * k * k / epsilon))

    def test_standard_viscosity_follows_the_cell_values(self) -> None:
        grid = make_grid()
        k = torch.linspace(0.1, 2.0, grid.num_cells, dtype=DTYPE)
        epsilon = torch.linspace(3.0, 0.5, grid.num_cells, dtype=DTYPE)
        nut = _standard_eddy().evaluate(_nut_inputs(grid, k, epsilon))
        torch.testing.assert_close(nut, 0.09 * k * k / epsilon)

    def test_realizable_without_strain_uses_the_constant_a0(self) -> None:
        # Zero gradient: Cmu = 1 / A0, so nut = k^2 / (A0 epsilon).
        grid = make_grid()
        inputs = _nut_inputs(
            grid, 2.0, 0.5, _shear_gradient(grid.num_cells, 0.0)
        )
        nut = _realizable_eddy(A0=4.0).evaluate(inputs)
        torch.testing.assert_close(nut, _uniform(grid, 4.0 / (4.0 * 0.5)))

    @pytest.mark.parametrize("rate", [0.5, 2.0, 10.0])
    def test_realizable_cmu_in_simple_shear(self, rate: float) -> None:
        # |S| = |W| = rate, As = 3 / sqrt(2): Cmu = 1 / (A0 + As rate k/eps).
        grid = make_grid()
        k, epsilon, a0 = 1.5, 0.8, 4.0
        inputs = _nut_inputs(
            grid, k, epsilon, _shear_gradient(grid.num_cells, rate)
        )
        nut = _realizable_eddy(A0=a0).evaluate(inputs)
        cmu = 1.0 / (a0 + 3.0 / math.sqrt(2.0) * rate * k / epsilon)
        torch.testing.assert_close(
            nut, _uniform(grid, cmu * k * k / epsilon), rtol=1e-8, atol=0
        )

    def test_realizable_viscosity_decreases_with_the_strain_rate(self) -> None:
        grid = make_grid()

        def value(rate: float) -> float:
            inputs = _nut_inputs(
                grid, 1.0, 1.0, _shear_gradient(grid.num_cells, rate)
            )
            return float(_realizable_eddy().evaluate(inputs)[0])

        assert value(0.0) > value(1.0) > value(5.0) > 0.0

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
        grid = flow.grid
        torch.testing.assert_close(
            out.transported[EPSILON].data, _uniform(grid, eps_new)
        )
        torch.testing.assert_close(
            out.transported[K].data, _uniform(grid, k_new)
        )

    def test_standard_model_rebuilds_nut_from_the_new_fields(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        out = _standard(schemes, solution).correct(
            flow.velocity(RATE), flow.phi(), flow.state(k=K0, epsilon=NU)
        )
        assert out.nut is not None
        assert out.nu_eff is not None
        torch.testing.assert_close(
            out.nut.data,
            0.09 * out.transported[K].data ** 2 / out.transported[EPSILON].data,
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
            assert [record.name for record in out.records] == [
                "epsilon",
                "k",
            ]
            assert all(record.performance.converged for record in out.records)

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
        torch.testing.assert_close(
            out.transported[EPSILON].data, _uniform(flow.grid, eps_new)
        )
        torch.testing.assert_close(
            out.transported[K].data, _uniform(flow.grid, k_new)
        )

    def test_nonpositive_values_are_bounded_before_the_solve(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
    ) -> None:
        out = _standard(schemes, solution).correct(
            flow.velocity(RATE), flow.phi(), flow.state(k=0.0, epsilon=0.0)
        )
        assert torch.all(out.transported[K].data > 0.0)
        assert torch.all(out.transported[EPSILON].data > 0.0)
        assert torch.isfinite(out.transported[K].data).all()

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
            flow.velocity(RATE), flow.phi(), state, time=TimeLevel(dt)
        )
        torch.testing.assert_close(
            out.transported[EPSILON].data, _uniform(flow.grid, eps_new)
        )
        torch.testing.assert_close(
            out.transported[K].data, _uniform(flow.grid, k_new)
        )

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
            transported=state.transported,
            gradient=_shear_gradient(flow.grid.num_cells, RATE),
        )
        k_new = nut.data[0] * RATE**2 * K0 / eps_new
        out = _realizable(schemes, solution).correct(velocity, phi, state)
        torch.testing.assert_close(
            out.transported[EPSILON].data, _uniform(flow.grid, eps_new)
        )
        torch.testing.assert_close(
            out.transported[K].data, _uniform(flow.grid, float(k_new))
        )

    @pytest.mark.parametrize(
        ("rate", "c1"), [(0.1, 0.43), (10.0, 18.75 / 23.75)]
    )
    def test_realizable_c1_is_floored_at_low_strain_and_grows_with_strain(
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
        torch.testing.assert_close(
            out.transported[EPSILON].data, _uniform(flow.grid, expected)
        )

    @pytest.mark.gpu
    def test_realizable_viscosity_matches_cuda(self) -> None:
        def run(grid: AxisProjectedGrid) -> Tensor:
            gradient = torch.zeros(grid.num_cells, 3, 3, dtype=DTYPE)
            gradient[:, 0, 0], gradient[:, 1, 1] = 3.0, 2.0
            gradient[:, 2, 2] = 1.0
            inputs = _nut_inputs(grid, 1.0, 2.0, gradient.to(grid.device))
            return _realizable_eddy().evaluate(inputs)

        assert_matches_cuda(run, make_grid())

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
            return torch.stack(
                [out.transported[K].data, out.transported[EPSILON].data]
            )

        assert_matches_cuda(run, make_grid())
