"""Building runtime boundary conditions from YAML entries."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from pydantic import TypeAdapter

from gridfoam.boundary.conditions.basic import (
    CalculatedBC,
    DirichletBC,
    EmptyBC,
    NeumannBC,
    NoSlipBC,
    SlipBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.factory import (
    BOUNDARY_CONDITION_BUILDERS,
    create_boundary_condition,
)
from gridfoam.boundary.conditions.flow import (
    FixedFluxPressureBC,
    InletOutletBC,
    PressureInletOutletVelocityBC,
    TotalPressureBC,
)
from gridfoam.boundary.conditions.heat import (
    ExternalWallHeatFluxTemperatureBC,
    MarshakRadiationBC,
)
from gridfoam.boundary.conditions.interfaces import (
    BoundaryCondition,
    CoupledBoundaryCondition,
    LocalBoundaryCondition,
)
from gridfoam.boundary.conditions.wall import (
    AlphatWallFunctionBC,
    EpsilonWallFunctionBC,
    KqRWallFunctionBC,
    NutKWallFunctionBC,
    NutUSpaldingWallFunctionBC,
    OmegaWallFunctionBC,
)
from gridfoam.meta.config.condition import BoundaryConditionConfig
from gridfoam.meta.enums import BoundaryConditionType, ExternalWallHeatFluxMode

_ADAPTER: TypeAdapter[BoundaryConditionConfig] = TypeAdapter(
    BoundaryConditionConfig
)
_CPU = torch.device("cpu")


def _build(
    entry: dict[str, object], dtype: torch.dtype = torch.float64
) -> BoundaryCondition:
    config = _ADAPTER.validate_python({"patches": ["wall"], **entry})
    return create_boundary_condition(config, dtype, _CPU)


_EXPECTED: list[tuple[dict[str, object], type[BoundaryCondition]]] = [
    ({"type": "zeroGradient"}, ZeroGradientBC),
    ({"type": "empty"}, EmptyBC),
    ({"type": "slip"}, SlipBC),
    ({"type": "noSlip"}, NoSlipBC),
    ({"type": "fixedFluxPressure"}, FixedFluxPressureBC),
    ({"type": "kqRWallFunction"}, KqRWallFunctionBC),
    ({"type": "fixedValue", "value": 1.0}, DirichletBC),
    ({"type": "fixedGradient", "value": 0.0}, NeumannBC),
    ({"type": "calculated", "value": 0.0}, CalculatedBC),
    ({"type": "inletOutlet", "value": [1.0, 0.0, 0.0]}, InletOutletBC),
    (
        {"type": "pressureInletOutletVelocity"},
        PressureInletOutletVelocityBC,
    ),
    ({"type": "totalPressure", "value": 0.0}, TotalPressureBC),
    ({"type": "nutkWallFunction"}, NutKWallFunctionBC),
    ({"type": "epsilonWallFunction"}, EpsilonWallFunctionBC),
    ({"type": "omegaWallFunction"}, OmegaWallFunctionBC),
    ({"type": "nutUSpaldingWallFunction"}, NutUSpaldingWallFunctionBC),
    ({"type": "alphatWallFunction"}, AlphatWallFunctionBC),
    (
        {"type": "externalWallHeatFluxTemperature", "mode": "flux", "q": 1.0},
        ExternalWallHeatFluxTemperatureBC,
    ),
    ({"type": "MarshakRadiation"}, MarshakRadiationBC),
]


class TestErrorHandling:
    def test_registry_is_read_only(self) -> None:
        with pytest.raises(TypeError):
            BOUNDARY_CONDITION_BUILDERS[BoundaryConditionType.EMPTY] = (  # type: ignore[index]
                lambda *_: EmptyBC()
            )

    @pytest.mark.untyped_input
    def test_unregistered_type_raises(self) -> None:
        config = SimpleNamespace(type="unknownCondition")
        with pytest.raises(ValueError, match="has no builder"):
            create_boundary_condition(
                config,  # type: ignore[arg-type]
                torch.float64,
                _CPU,
            )

    @pytest.mark.parametrize(
        "entry",
        [
            {"type": "externalWallHeatFluxTemperature", "mode": "power"},
            {"type": "externalWallHeatFluxTemperature", "mode": "flux"},
            {
                "type": "externalWallHeatFluxTemperature",
                "mode": "coefficient",
                "h": 1.0,
            },
        ],
    )
    def test_heat_mode_without_required_field_raises(
        self, entry: dict[str, object]
    ) -> None:
        with pytest.raises(ValueError, match="requires"):
            _build(entry)


class TestNumerics:
    def test_every_type_has_a_builder(self) -> None:
        assert set(BOUNDARY_CONDITION_BUILDERS) == set(BoundaryConditionType)

    def test_expected_cases_cover_every_type(self) -> None:
        seen = {entry["type"] for entry, _ in _EXPECTED}
        assert seen == {member.value for member in BoundaryConditionType}

    @pytest.mark.parametrize(("entry", "expected"), _EXPECTED)
    def test_every_condition_is_local_or_coupled(
        self, entry: dict[str, object], expected: type[BoundaryCondition]
    ) -> None:
        # correct_coupled_boundary evaluates exactly these two contracts;
        # a condition outside both would never be evaluated.
        assert issubclass(
            expected, (LocalBoundaryCondition, CoupledBoundaryCondition)
        )
        assert not issubclass(expected, LocalBoundaryCondition) or (
            not issubclass(expected, CoupledBoundaryCondition)
        )

    @pytest.mark.parametrize(
        ("flag", "exceptions"),
        [
            ("evaluated", {EmptyBC}),
            ("implicit", {CalculatedBC}),
            ("binds_value", {DirichletBC}),
        ],
    )
    def test_flag_differs_from_its_default_only_where_expected(
        self, flag: str, exceptions: set[type[BoundaryCondition]]
    ) -> None:
        default = getattr(BoundaryCondition, flag)
        differing = {
            expected
            for _, expected in _EXPECTED
            if getattr(expected, flag) != default
        }
        assert differing == exceptions

    @pytest.mark.parametrize(("entry", "expected"), _EXPECTED)
    def test_type_selects_condition(
        self, entry: dict[str, object], expected: type[BoundaryCondition]
    ) -> None:
        assert type(_build(entry)) is expected

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_value_tensor_uses_requested_dtype(
        self, dtype: torch.dtype
    ) -> None:
        condition = _build(
            {"type": "fixedValue", "value": [1.0, 2.0, 3.0]}, dtype
        )
        assert isinstance(condition, DirichletBC)
        assert condition.value.dtype == dtype
        assert condition.value.tolist() == [1.0, 2.0, 3.0]

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(None, None), ([0.0, 1.0, 0.0], [0.0, 1.0, 0.0])],
    )
    def test_pressure_inlet_outlet_tangential_velocity_is_optional(
        self, value: list[float] | None, expected: list[float] | None
    ) -> None:
        entry: dict[str, object] = {"type": "pressureInletOutletVelocity"}
        if value is not None:
            entry["value"] = value
        condition = _build(entry)
        assert isinstance(condition, PressureInletOutletVelocityBC)
        tangential = condition.tangential_velocity
        if expected is None:
            assert tangential is None
        else:
            assert tangential is not None
            assert tangential.tolist() == expected

    def test_total_pressure_reads_gamma(self) -> None:
        condition = _build(
            {"type": "totalPressure", "value": 5.0, "gamma": 1.4}
        )
        assert isinstance(condition, TotalPressureBC)
        assert condition.gamma == 1.4
        assert float(condition.p0) == 5.0

    def test_nutk_wall_function_reads_constants(self) -> None:
        condition = _build(
            {"type": "nutkWallFunction", "Cmu": 0.1, "kappa": 0.4, "E": 9.0}
        )
        assert condition == NutKWallFunctionBC(0.1, 0.4, 9.0)

    def test_alphat_wall_function_reads_constants(self) -> None:
        condition = _build(
            {"type": "alphatWallFunction", "Pr": 0.9, "Prt": 1.0}
        )
        assert condition == AlphatWallFunctionBC(Pr=0.9, Prt=1.0)

    def test_external_wall_heat_flux_reads_layers(self) -> None:
        condition = _build(
            {
                "type": "externalWallHeatFluxTemperature",
                "mode": "coefficient",
                "h": 10.0,
                "Ta": 300.0,
                "thicknessLayers": [0.1, 0.2],
                "kappaLayers": [1.0, 2.0],
                "qrRelaxation": 0.5,
            }
        )
        assert isinstance(condition, ExternalWallHeatFluxTemperatureBC)
        assert condition.mode is ExternalWallHeatFluxMode.COEFFICIENT
        assert condition.thickness_layers == (0.1, 0.2)
        assert condition.kappa_layers == (1.0, 2.0)
        assert condition.qr_relaxation == 0.5

    @pytest.mark.parametrize(
        ("emissivity", "expected"), [(0.0, 1.0), (-1.0, 1.0), (0.6, 0.6)]
    )
    def test_marshak_emissivity_defaults_when_nonpositive(
        self, emissivity: float, expected: float
    ) -> None:
        condition = _build(
            {"type": "MarshakRadiation", "emissivity": emissivity}
        )
        assert condition == MarshakRadiationBC(emissivity=expected)
