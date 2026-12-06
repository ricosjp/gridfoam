"""Spalart-Allmaras modified-viscosity transport and eddy viscosity."""

from __future__ import annotations

from collections.abc import Callable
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
    SpalartAllmarasTurbulence,
    TurbulenceConfig,
)
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import NU_TILDA, FieldName
from gridfoam.meta.term_names import destruction_name
from gridfoam.physics.turbulence.factory import make_turbulence
from gridfoam.physics.turbulence.interfaces import ITurbulenceModel, NutInputs
from gridfoam.physics.turbulence.ras.spalart_allmaras import (
    SpalartAllmarasEddyViscosity,
)
from gridfoam.physics.turbulence.state import TurbulenceState, store_old_time
from gridfoam.utils.dimensions import (
    DimensionMismatchError,
    PhlowerDimensionTensor,
    dimless,
    dimViscosity,
)

if TYPE_CHECKING:
    from tests.unit.physics.turbulence.conftest import ShearFlow

DTYPE = torch.float64
ADAPTER: TypeAdapter[TurbulenceConfig] = TypeAdapter(TurbulenceConfig)
NU, DISTANCE, RATE = 1e-3, 0.1, 2.0


def _config(**extra: object) -> SpalartAllmarasTurbulence:
    model = ADAPTER.validate_python(
        {"simulationType": "RAS", "model": "SpalartAllmaras", **extra}
    )
    assert isinstance(model, SpalartAllmarasTurbulence)
    return model


MODEL = _config()


@pytest.fixture
def transport(
    schemes: FvDiscretization, solution: SolverProvider
) -> ITurbulenceModel:
    """Spalart-Allmaras with the default coefficients."""
    return make_turbulence(MODEL, SolverContext(schemes, solution))


def _nut(
    grid: IGrid,
    tilda: float | None,
    *,
    nu: float = NU,
    dimension: PhlowerDimensionTensor = dimViscosity,
    cv1: float = MODEL.Cv1,
) -> Tensor:
    """``nut`` of a uniform ``nuTilda``; ``None`` leaves it out."""
    transported = (
        {}
        if tilda is None
        else {
            NU_TILDA: CellField.uniform(grid, tilda, dimension, name=NU_TILDA)
        }
    )
    inputs = NutInputs(
        CellField.uniform(grid, nu, dimViscosity, name=FieldName("nu")),
        transported,
    )
    return SpalartAllmarasEddyViscosity(_config(Cv1=cv1)).evaluate(inputs)


def _state(flow: ShearFlow, tilda: float) -> TurbulenceState:
    """Uniform ``nuTilda`` at a uniform wall distance."""
    return flow.state(nu_tilda=tilda, distance=DISTANCE, nu=NU)


def _step(
    transport: ITurbulenceModel, flow: ShearFlow, state: TurbulenceState
) -> TurbulenceState:
    """One correction in the simple shear of ``RATE``."""
    return transport.correct(flow.velocity(RATE), flow.phi(), state)


def _wall_destruction(
    model: SpalartAllmarasTurbulence, tilda: Tensor, stilda: Tensor
) -> Tensor:
    """``fw`` of the Spalart-Allmaras paper for a uniform wall distance."""
    r = torch.clamp(tilda / (stilda * (model.kappa * DISTANCE) ** 2), max=10.0)
    g = r + model.Cw2 * (r**6 - r)
    cw3 = model.Cw3**6
    return g * ((1.0 + cw3) / (g**6 + cw3)) ** (1.0 / 6.0)


def _sources(
    model: SpalartAllmarasTurbulence, tilda: Tensor, *, ft2: bool
) -> tuple[Tensor, Tensor]:
    """Production ``P`` and destruction coefficient ``D`` at ``tilda``."""
    chi: Tensor = tilda / NU
    fv1 = chi**3 / (chi**3 + model.Cv1**3)
    fv2 = 1.0 - chi / (1.0 + chi * fv1)
    stilda = torch.clamp(
        RATE + fv2 * tilda / (model.kappa * DISTANCE) ** 2,
        min=model.Cs * RATE,
    )
    cw1 = model.Cb1 / model.kappa**2 + (1.0 + model.Cb2) / model.sigma_nut
    fw = _wall_destruction(model, tilda, stilda)
    ft2_value = (
        model.Ct3 * torch.exp(-model.Ct4 * torch.square(chi))
        if ft2
        else torch.zeros_like(chi)
    )
    production = model.Cb1 * stilda * tilda * (1.0 - ft2_value)
    destruction = (
        (cw1 * fw - model.Cb1 / model.kappa**2 * ft2_value)
        * tilda
        / DISTANCE**2
    )
    return production, destruction


def _linearised(
    model: SpalartAllmarasTurbulence, tilda: float, *, ft2: bool = False
) -> tuple[float, float, float]:
    """``P``, ``D`` and ``-dN/dnuTilda`` with ``N = P - D nuTilda``."""
    value = torch.tensor(tilda, dtype=DTYPE, requires_grad=True)
    production, destruction = _sources(model, value, ft2=ft2)
    (slope,) = torch.autograd.grad(production - destruction * value, value)
    return float(production), float(destruction), -float(slope)


def _newton_step(
    model: SpalartAllmarasTurbulence,
    tilda: float,
    *,
    ft2: bool,
    dt: float | None = None,
) -> float:
    """One uniform ``nuTilda`` update with the Newton source split.

    The implicit coefficient is ``a = max(D, -dN/dnuTilda)``, and the
    destruction gains the explicit part ``(a - D) nuTilda``.
    """
    production, destruction, slope = _linearised(model, tilda, ft2=ft2)
    implicit = max(destruction, slope)
    source = production + (implicit - destruction) * tilda
    if dt is None:
        return source / implicit
    return (tilda / dt + source) / (1.0 / dt + implicit)


def _march(
    transport: ITurbulenceModel, flow: ShearFlow, tilda: float, steps: int
) -> list[Tensor]:
    """``nuTilda`` after each of ``steps`` corrections from a uniform start."""
    state = _state(flow, tilda)
    history = []
    for _ in range(steps):
        state = _step(transport, flow, state)
        history.append(state.transported[NU_TILDA].data)
    return history


def _without_modified_viscosity(flow: ShearFlow) -> TurbulenceState:
    return flow.state(distance=DISTANCE)


def _misnamed(flow: ShearFlow) -> TurbulenceState:
    state = _state(flow, 1e-3)
    tilda = state.get(NU_TILDA)
    assert tilda is not None
    return state.with_transported({NU_TILDA: tilda.with_name(FieldName("nut"))})


def _without_distance(flow: ShearFlow) -> TurbulenceState:
    return flow.state(nu_tilda=1e-3)


class TestErrorHandling:
    @pytest.mark.parametrize(
        ("build", "message"),
        [
            (_without_modified_viscosity, "nuTilda must be a scalar"),
            (_misnamed, "requires the field name nuTilda"),
            (_without_distance, "requires the wall distance"),
        ],
        ids=["no-nuTilda", "misnamed", "no-distance"],
    )
    def test_invalid_state_is_rejected(
        self,
        flow: ShearFlow,
        transport: ITurbulenceModel,
        build: Callable[[ShearFlow], TurbulenceState],
        message: str,
    ) -> None:
        with pytest.raises(ValueError, match=message):
            transport.correct(flow.velocity(), flow.phi(), build(flow))

    def test_eddy_viscosity_without_modified_viscosity_is_rejected(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="requires nuTilda"):
            _nut(make_grid(), None)

    def test_eddy_viscosity_of_a_dimensionless_field_is_rejected(
        self,
    ) -> None:
        with pytest.raises(DimensionMismatchError, match="nuTilda"):
            _nut(make_grid(), 1.0, dimension=dimless)


class TestNumerics:
    @pytest.mark.parametrize(
        ("ratio", "fv1"), [(0.0, 0.0), (7.1, 0.5), (1e4, 1.0)]
    )
    def test_eddy_viscosity_is_damped_by_fv1(
        self, ratio: float, fv1: float
    ) -> None:
        # nut = nuTilda fv1 with fv1 = 1/2 at chi = Cv1 and 1 for large chi.
        grid = make_grid()
        nut = _nut(grid, ratio * NU, cv1=7.1)
        torch.testing.assert_close(
            nut,
            torch.full((grid.num_cells,), fv1 * ratio * NU, dtype=DTYPE),
            rtol=1e-6,
            atol=0,
        )

    @pytest.mark.parametrize("tilda", [0.0, 1e-3])
    def test_eddy_viscosity_stays_finite_without_molecular_viscosity(
        self, tilda: float
    ) -> None:
        # chi = nuTilda / max(nu, SMALL), as in the transport equation.
        grid = make_grid()
        nut = _nut(grid, tilda, nu=0.0)
        torch.testing.assert_close(
            nut,
            torch.full((grid.num_cells,), tilda, dtype=DTYPE),
            rtol=1e-12,
            atol=0,
        )

    @pytest.mark.parametrize("ft2", [False, True], ids=["plain", "tripped"])
    @pytest.mark.parametrize("tilda", [2e-3, 1e-2, 5e-2])
    def test_uniform_step_is_the_newton_update(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
        tilda: float,
        ft2: bool,
        dt: float | None,
    ) -> None:
        # A uniform field has no transport, so one step is the Newton
        # update of the local production-destruction balance.
        model = _config(ft2=ft2)
        state = _state(flow, tilda)
        if dt is not None:
            state = store_old_time(state, dt, schemes)
        out = make_turbulence(model, SolverContext(schemes, solution)).correct(
            flow.velocity(RATE), flow.phi(), state, time=TimeLevel(dt)
        )
        expected = _newton_step(model, tilda, ft2=ft2, dt=dt)
        torch.testing.assert_close(
            out.transported[NU_TILDA].data,
            torch.full((flow.grid.num_cells,), expected, dtype=DTYPE),
        )

    def test_trip_term_changes_the_reference_balance(self) -> None:
        """The tripped Newton-step cases differ from the plain ones."""
        tripped = _newton_step(_config(ft2=True), 2e-3, ft2=True)
        assert tripped != pytest.approx(_newton_step(MODEL, 2e-3, ft2=False))

    def test_wall_cell_converges_without_a_two_step_cycle(
        self, flow: ShearFlow, transport: ITurbulenceModel
    ) -> None:
        # At this nuTilda the lagged map nuTilda -> P/D has slope
        # 1 - (-N')/D < -1, so it would oscillate with growing amplitude.
        tilda = 2e-3
        _, lagged, newton = _linearised(MODEL, tilda)
        assert 1.0 - newton / lagged < -1.0
        history = _march(transport, flow, tilda, 20)
        steps = torch.diff(torch.stack([h[0] for h in history]))
        assert torch.all(steps <= 0.0) or torch.all(steps >= 0.0)
        production, destruction = _sources(MODEL, history[-1], ft2=False)
        torch.testing.assert_close(production, destruction * history[-1])

    @pytest.mark.parametrize("weight", [0.5, 2.0])
    def test_destruction_weight_scales_the_whole_destruction(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
        weight: float,
    ) -> None:
        # The Newton correction lives in the destruction term, so a weight
        # w on that term converges to P = w D nuTilda.
        key = (EquationName.MODIFIED_VISCOSITY, destruction_name(NU_TILDA))
        context = SolverContext(
            schemes, solution, {key: torch.tensor(weight, dtype=DTYPE)}
        )
        final = _march(make_turbulence(MODEL, context), flow, 1e-2, 40)[-1]
        production, destruction = _sources(MODEL, final, ft2=False)
        torch.testing.assert_close(production, weight * destruction * final)

    def test_eddy_viscosity_follows_the_new_modified_viscosity(
        self, flow: ShearFlow, transport: ITurbulenceModel
    ) -> None:
        out = _step(transport, flow, _state(flow, 1e-2))
        assert out.nut is not None
        assert out.nu_eff is not None
        tilda = out.transported[NU_TILDA].data
        chi3 = (tilda / NU) ** 3
        torch.testing.assert_close(
            out.nut.data, tilda * chi3 / (chi3 + MODEL.Cv1**3)
        )
        torch.testing.assert_close(out.nu_eff.data, out.nut.data + NU)

    def test_one_solve_record_is_returned(
        self, flow: ShearFlow, transport: ITurbulenceModel
    ) -> None:
        out = _step(transport, flow, _state(flow, 1e-2))
        assert [record.name for record in out.records] == ["nuTilda"]
        assert out.records[0].performance.converged

    def test_irrotational_flow_only_destroys_modified_viscosity(
        self, flow: ShearFlow, transport: ITurbulenceModel
    ) -> None:
        # Without rotation the production only survives through fv2 and
        # Cs * Omega = 0; a large nuTilda then decays.
        tilda = 1e-2
        out = transport.correct(
            flow.velocity(0.0), flow.phi(), _state(flow, tilda)
        )
        assert torch.all(out.transported[NU_TILDA].data < tilda)
        assert torch.all(out.transported[NU_TILDA].data > 0.0)

    @pytest.mark.gpu
    def test_step_matches_cuda(
        self,
        flow_on: Callable[[AxisProjectedGrid], ShearFlow],
        transport: ITurbulenceModel,
    ) -> None:
        def run(grid: AxisProjectedGrid) -> Tensor:
            flow = flow_on(grid)
            return (
                _step(transport, flow, _state(flow, 1e-2))
                .transported[NU_TILDA]
                .data
            )

        assert_matches_cuda(run, make_grid())
