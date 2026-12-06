"""Field labels built from other field names."""

from __future__ import annotations

import pytest

from gridfoam.meta.field_names import (
    VELOCITY,
    FieldName,
    div_field_name,
    field_name,
    viscous_stress_name,
)


class TestNumerics:
    def test_case_file_label_is_kept_unchanged(self) -> None:
        assert field_name("psi") == "psi"

    def test_divergence_label_names_the_flux_then_the_field(self) -> None:
        assert div_field_name(VELOCITY) == "div(phi, U)"
        assert div_field_name(VELOCITY, FieldName("phiHbyA")) == (
            "div(phiHbyA, U)"
        )

    @pytest.mark.parametrize(
        ("velocity", "expected"),
        [
            (VELOCITY, "(nuEff*dev2(T(grad(U))))"),
            (FieldName("Ua"), "(nuEff*dev2(T(grad(Ua))))"),
        ],
    )
    def test_viscous_stress_key_wraps_the_velocity_gradient(
        self, velocity: FieldName, expected: str
    ) -> None:
        assert viscous_stress_name(velocity) == expected
