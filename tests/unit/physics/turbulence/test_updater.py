"""The ``nut`` refresh and momentum viscosity every model delegates to."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from pydantic import TypeAdapter

from gridfoam.boundary.conditions.wall import NutKWallFunctionBC
from gridfoam.core.fields import CellField
from gridfoam.equation.context import SolverContext
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.performance import (
    ScalarPerformance,
    SolveRecord,
    SolverPerformance,
)
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config.property import (
    TurbulenceConfig,
)
from gridfoam.meta.enums import DomainBoundaryPatch as Patch
from gridfoam.meta.field_names import EPSILON, FieldName, K
from gridfoam.physics.turbulence.factory import make_turbulence
from gridfoam.physics.turbulence.registry import (
    closure_of,
    turbulent_viscosity,
)
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.physics.turbulence.updater import EddyViscosityUpdater
from gridfoam.utils.dimensions import (
    dimTurbulentDissipationRate,
    dimTurbulentKineticEnergy,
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


@pytest.fixture
def k_epsilon(
    schemes: FvDiscretization, solution: SolverProvider
) -> EddyViscosityUpdater:
    return closure_of(K_EPSILON).updater(
        K_EPSILON, SolverContext(schemes, solution)
    )


@pytest.fixture
def smagorinsky(
    schemes: FvDiscretization, solution: SolverProvider
) -> EddyViscosityUpdater:
    return closure_of(SMAGORINSKY).updater(
        SMAGORINSKY, SolverContext(schemes, solution)
    )


def _k_epsilon_state(
    flow: ShearFlow, nut: CellField | None = None
) -> TurbulenceState:
    return TurbulenceState(
        flow.nu(),
        {
            K: flow.scalar("k", 2.0, dimTurbulentKineticEnergy),
            EPSILON: flow.scalar("epsilon", 0.5, dimTurbulentDissipationRate),
        },
        nut=nut,
    )


def _uniform(flow: ShearFlow, value: float) -> torch.Tensor:
    return torch.full((flow.grid.num_cells,), value, dtype=DTYPE)


def _shear(flow: ShearFlow, rate: float) -> torch.Tensor:
    """Exact gradient of ``flow.velocity(rate)``."""
    gradient = torch.zeros(flow.grid.num_cells, 3, 3, dtype=DTYPE)
    gradient[:, 0, 1] = rate
    return gradient


class TestErrorHandling:
    def test_nut_wall_function_without_k_is_rejected(
        self, flow: ShearFlow, k_epsilon: EddyViscosityUpdater
    ) -> None:
        template = flow.scalar(
            "nut",
            0.0,
            dimViscosity,
            {Patch.Y_MINUS: NutKWallFunctionBC()},
            corrected=False,
        )
        state = TurbulenceState(
            flow.nu(),
            {EPSILON: flow.scalar("epsilon", 1.0, dimTurbulentDissipationRate)},
            nut=template,
        )
        with pytest.raises(ValueError, match="nutkWallFunction requires k"):
            k_epsilon.lagged(state, flow.velocity(), flow.phi(), None)


class TestNumerics:
    def test_gradient_is_formed_only_when_the_closure_reads_it(
        self,
        flow: ShearFlow,
        k_epsilon: EddyViscosityUpdater,
        smagorinsky: EddyViscosityUpdater,
    ) -> None:
        velocity, phi = flow.velocity(2.0), flow.phi()
        assert k_epsilon.gradient(velocity, phi) is None
        gradient = smagorinsky.gradient(velocity, phi)
        assert gradient is not None
        torch.testing.assert_close(gradient, _shear(flow, 2.0))

    def test_rebuild_forms_nut_and_the_effective_viscosity(
        self, flow: ShearFlow, k_epsilon: EddyViscosityUpdater
    ) -> None:
        records = (
            SolveRecord(
                FieldName("k"),
                SolverPerformance.from_scalar(
                    "PBiCGStab", ScalarPerformance(1.0, 1e-8)
                ),
            ),
        )
        rebuilt = k_epsilon.rebuild(
            _k_epsilon_state(flow),
            flow.velocity(),
            flow.phi(),
            records=records,
        )
        nut = CMU * 2.0**2 / 0.5
        assert rebuilt.nut is not None
        assert rebuilt.nu_eff is not None
        torch.testing.assert_close(rebuilt.nut.data, _uniform(flow, nut))
        torch.testing.assert_close(
            rebuilt.nu_eff.data, _uniform(flow, nut + 1e-3)
        )
        assert rebuilt.nut.name == "nut"
        assert rebuilt.nu_eff.name == "nuEff"
        assert rebuilt.records == records
        assert rebuilt.nu_eff.boundary is not None
        assert rebuilt.nu_eff.boundary.values is not None

    def test_rebuild_uses_the_supplied_fields_over_the_stored_ones(
        self, flow: ShearFlow, k_epsilon: EddyViscosityUpdater
    ) -> None:
        state = _k_epsilon_state(flow)
        new_k = flow.scalar("k", 1.0, dimTurbulentKineticEnergy)
        rebuilt = k_epsilon.rebuild(
            state, flow.velocity(), flow.phi(), transported={K: new_k}
        )
        assert rebuilt.get(K) is new_k
        assert rebuilt.get(EPSILON) is state.get(EPSILON)
        assert rebuilt.nut is not None
        torch.testing.assert_close(
            rebuilt.nut.data, _uniform(flow, CMU * 1.0 / 0.5)
        )

    def test_rebuild_keeps_the_patch_conditions_of_the_stored_nut(
        self, flow: ShearFlow, k_epsilon: EddyViscosityUpdater
    ) -> None:
        state = _k_epsilon_state(
            flow, nut=flow.scalar("nut", 0.0, dimViscosity)
        )
        rebuilt = k_epsilon.rebuild(state, flow.velocity(), flow.phi())
        assert rebuilt.nut is not None
        assert rebuilt.nut.boundary is not None
        assert set(rebuilt.nut.boundary.patches) == set(flow.grid.patches)

    def test_lagged_nut_keeps_the_stored_values(
        self, flow: ShearFlow, k_epsilon: EddyViscosityUpdater
    ) -> None:
        stored = flow.scalar("nut", 0.123, dimViscosity)
        nut = k_epsilon.lagged(
            _k_epsilon_state(flow, nut=stored),
            flow.velocity(),
            flow.phi(),
            None,
        )
        torch.testing.assert_close(nut.data, stored.data)

    def test_lagged_nut_is_recomputed_when_absent(
        self, flow: ShearFlow, k_epsilon: EddyViscosityUpdater
    ) -> None:
        nut = k_epsilon.lagged(
            _k_epsilon_state(flow), flow.velocity(), flow.phi(), None
        )
        torch.testing.assert_close(nut.data, _uniform(flow, CMU * 4.0 / 0.5))

    def test_momentum_viscosity_reuses_a_stored_effective_viscosity(
        self, flow: ShearFlow, k_epsilon: EddyViscosityUpdater
    ) -> None:
        built = k_epsilon.momentum_viscosity(
            _k_epsilon_state(flow), flow.velocity(), flow.phi()
        )
        assert built.nu_eff is not None
        changed = built.with_transported(
            {K: flow.scalar("k", 9.0, dimTurbulentKineticEnergy)}
        )
        again = k_epsilon.momentum_viscosity(
            changed, flow.velocity(), flow.phi()
        )
        assert again.nu_eff is built.nu_eff
        assert again.nut is built.nut

    @pytest.mark.parametrize(
        ("config", "fields"),
        [
            ({"simulationType": "LES", "model": "Smagorinsky"}, {}),
            (
                {"simulationType": "RAS", "model": "kEpsilon"},
                {"k": 1.5, "epsilon": 0.8},
            ),
            (
                {"simulationType": "RAS", "model": "SpalartAllmaras"},
                {"nu_tilda": 1e-2, "distance": 0.1},
            ),
        ],
        ids=["algebraic", "two-equation", "Spalart-Allmaras"],
    )
    def test_every_model_delegates_momentum_viscosity_to_its_updater(
        self,
        flow: ShearFlow,
        schemes: FvDiscretization,
        solution: SolverProvider,
        config: dict[str, object],
        fields: dict[str, float],
    ) -> None:
        """Each model class builds ``nuEff`` once and then reuses it."""
        model = make_turbulence(
            ADAPTER.validate_python(config), SolverContext(schemes, solution)
        )
        built = model.momentum_viscosity(
            flow.state(**fields), flow.velocity(2.0), flow.phi()
        )
        assert built.nut is not None
        assert built.nu_eff is not None
        torch.testing.assert_close(
            built.nu_eff.data, built.nut.data + flow.nu().data
        )
        again = model.momentum_viscosity(built, flow.velocity(9.0), flow.phi())
        assert again is built

    def test_momentum_viscosity_builds_nut_when_none_is_stored(
        self, flow: ShearFlow, smagorinsky: EddyViscosityUpdater
    ) -> None:
        built = smagorinsky.momentum_viscosity(
            flow.state(), flow.velocity(2.0), flow.phi()
        )
        expected = turbulent_viscosity(
            SMAGORINSKY, flow.nu(), gradient=_shear(flow, 2.0)
        )
        assert built.nut is not None
        assert built.nu_eff is not None
        assert torch.all(expected.data > 0.0)
        torch.testing.assert_close(built.nut.data, expected.data)
        torch.testing.assert_close(
            built.nu_eff.data, built.nut.data + flow.nu().data
        )
