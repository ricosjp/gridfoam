"""Frozen turbulence configurations and a stub for algorithm tests."""

from __future__ import annotations

from typing import final, override

from pydantic import TypeAdapter

from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolvePass, TimeLevel
from gridfoam.meta.config.property import TurbulenceConfig
from gridfoam.physics.turbulence.interfaces import ITurbulenceModel
from gridfoam.physics.turbulence.state import TurbulenceState

_ADAPTER: TypeAdapter[TurbulenceConfig] = TypeAdapter(TurbulenceConfig)


def _model(**data: object) -> TurbulenceConfig:
    return _ADAPTER.validate_python(data)


STOKES = _model(simulationType="laminar")
GENERALIZED = _model(
    simulationType="laminar",
    model="generalizedNewtonian",
    viscosity={
        "type": "CrossPowerLaw",
        "nu0": 0.4,
        "nuInf": 0.02,
        "m": 3.0,
        "n": 1.5,
    },
)
K_EPSILON = _model(simulationType="RAS", model="kEpsilon")
REALIZABLE = _model(simulationType="RAS", model="realizableKE")
SST = _model(simulationType="RAS", model="kOmegaSST")
SPALART = _model(simulationType="RAS", model="SpalartAllmaras")
SMAGORINSKY = _model(simulationType="LES", model="Smagorinsky")
WALE = _model(simulationType="LES", model="WALE")
SIGMA = _model(simulationType="LES", model="sigma")


def without_turbulence(config: TurbulenceConfig) -> TurbulenceConfig:
    """Validate the same input with its turbulence switch turned off."""
    data = config.model_dump(by_alias=True, exclude_unset=True)
    return _ADAPTER.validate_python({**data, "turbulence": False})


_PASS = SolvePass()
_STEADY = TimeLevel()


@final
class StubTurbulence(ITurbulenceModel):
    """Model for checking that ``with_turbulence`` installs it."""

    @override
    def momentum_viscosity(
        self, state: TurbulenceState, velocity: CellField, phi: FaceField
    ) -> TurbulenceState:
        return state

    @override
    def correct(
        self,
        velocity: CellField,
        phi: FaceField,
        state: TurbulenceState,
        solve_pass: SolvePass = _PASS,
        time: TimeLevel = _STEADY,
    ) -> TurbulenceState:
        return state
