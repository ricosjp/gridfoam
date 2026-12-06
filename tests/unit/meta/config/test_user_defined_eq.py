"""User scalar-transport flux names and diffusivity values."""

from __future__ import annotations

import pytest

from gridfoam.meta.config.user_defined_eq import ScalarTransportConfig
from gridfoam.meta.enums import (
    DiffusivityType,
    EquationStage,
    EquationType,
)


def _equation(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "name": "passive",
        "field": "psi",
        "diffusivity": {"type": "constant", "value": 0.25},
    }
    data.update(overrides)
    return data


class TestErrorHandling:
    """Flux names other than ``phi`` or null."""

    @pytest.mark.parametrize("flux", ["rhoPhi", "phiU", ""])
    def test_rejects_unknown_flux(self, flux: str) -> None:
        with pytest.raises(ValueError, match="unknown flux"):
            ScalarTransportConfig.model_validate(_equation(flux=flux))


class TestNumerics:
    """Accepted fluxes, stages and diffusivity selections."""

    @pytest.mark.parametrize("flux", [None, "phi"])
    def test_phi_or_null_flux_is_kept(self, flux: str | None) -> None:
        parsed = ScalarTransportConfig.model_validate(_equation(flux=flux))
        assert parsed.flux == flux

    def test_omitted_entries_default_to_transient_phi_convection(self) -> None:
        parsed = ScalarTransportConfig.model_validate(_equation())
        assert parsed.type is EquationType.SCALAR_TRANSPORT
        assert parsed.flux == "phi"
        assert parsed.stage is EquationStage.AFTER_PRESSURE
        assert parsed.is_transient is True
        assert parsed.source == pytest.approx(0.0)
        assert parsed.diffusivity.type is DiffusivityType.CONSTANT
        assert parsed.diffusivity.value == pytest.approx(0.25)

    def test_field_diffusivity_and_explicit_stage_are_parsed(self) -> None:
        parsed = ScalarTransportConfig.model_validate(
            _equation(
                stage="beforeMomentum",
                is_transient=False,
                source=3.5,
                flux=None,
                diffusivity={"type": "field", "field": "gamma"},
            )
        )
        assert parsed.stage is EquationStage.BEFORE_MOMENTUM
        assert parsed.is_transient is False
        assert parsed.source == pytest.approx(3.5)
        assert parsed.flux is None
        assert parsed.diffusivity.type is DiffusivityType.FIELD
        assert parsed.diffusivity.field == "gamma"
