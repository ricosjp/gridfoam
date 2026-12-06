"""Equation-term names, which double as fvSchemes keys and weight keys."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from gridfoam.meta.field_names import FieldName, viscous_stress_name
from gridfoam.meta.term_names import (
    TermName,
    buoyancy_name,
    convection_diffusion_terms,
    cross_diffusion_name,
    ddt_name,
    destruction_name,
    dilatation_name,
    dissipation_name,
    div_name,
    laplacian_name,
    production_name,
    source_name,
    stress_divergence_name,
)

K = FieldName("k")


class TestNumerics:
    @pytest.mark.parametrize(
        ("build", "expected"),
        [
            (ddt_name, "ddt(k)"),
            (div_name, "div(phi, k)"),
            (laplacian_name, "laplacian(k)"),
            (source_name, "source(k)"),
            (production_name, "production(k)"),
            (dilatation_name, "dilatation(k)"),
            (dissipation_name, "dissipation(k)"),
            (cross_diffusion_name, "crossDiffusion(k)"),
            (destruction_name, "destruction(k)"),
        ],
    )
    def test_single_field_term_wraps_the_field_name(
        self, build: Callable[[FieldName], TermName], expected: str
    ) -> None:
        assert build(K) == expected

    def test_convection_names_the_given_flux(self) -> None:
        assert div_name(K, FieldName("phiHbyA")) == "div(phiHbyA, k)"

    def test_laplacian_names_the_diffusivity_before_the_field(self) -> None:
        assert laplacian_name(K, FieldName("DkEff")) == "laplacian(DkEff, k)"

    def test_stress_divergence_is_the_divergence_of_the_viscous_stress(
        self,
    ) -> None:
        assert stress_divergence_name() == f"div({viscous_stress_name()})"
        assert (
            stress_divergence_name(FieldName("Ua"))
            == "div((nuEff*dev2(T(grad(Ua)))))"
        )

    def test_buoyancy_is_the_reconstructed_face_source(self) -> None:
        assert buoyancy_name() == "reconstruct((-ghf*snGrad(rhok))*magSf)"

    @pytest.mark.parametrize(
        ("flux", "convection"),
        [(None, "div(phi, k)"), (FieldName("phiHbyA"), "div(phiHbyA, k)")],
    )
    def test_convection_diffusion_terms_are_ddt_div_and_laplacian(
        self, flux: FieldName | None, convection: str
    ) -> None:
        diffusivity = FieldName("DkEff")
        terms = (
            convection_diffusion_terms(K, diffusivity)
            if flux is None
            else convection_diffusion_terms(K, diffusivity, flux)
        )
        assert terms == {"ddt(k)", convection, "laplacian(DkEff, k)"}
