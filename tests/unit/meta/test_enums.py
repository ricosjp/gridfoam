"""Conversions and rejected tokens for mesh, scheme and model enums."""

from __future__ import annotations

from enum import StrEnum

import pytest
import torch
from fluxel import CoordinateType, Direction

from gridfoam.meta.enums import (
    ApplicationType,
    CoordinateSystem,
    DdtScheme,
    DeviceType,
    DivScheme,
    DomainBoundaryPatch,
    LaplacianScheme,
    PrecisionType,
    SnGradScheme,
    SolverType,
)


class TestErrorHandling:
    """Tokens and Fluxel codes the enums refuse."""

    @pytest.mark.parametrize(
        ("enum_type", "token"),
        [
            (DeviceType, "gpu"),
            (ApplicationType, "compressible"),
            (DdtScheme, "crank"),
            (DivScheme, "Gauss linearV"),
            (SolverType, "CG"),
            (PrecisionType, "float16"),
        ],
    )
    def test_rejects_unknown_token(
        self, enum_type: type[StrEnum], token: str
    ) -> None:
        with pytest.raises(ValueError):
            enum_type(token)

    @pytest.mark.parametrize("code", [CoordinateType.Spherical, 99])
    def test_rejects_unknown_coordinate_code(self, code: int) -> None:
        """Spherical Fluxel codes are not a case coordinate system."""
        with pytest.raises(ValueError, match="Invalid coordinate type"):
            CoordinateSystem.from_coordinate_type(code)


class TestNumerics:
    """Parsed tokens, Fluxel ids and scheme flags."""

    @pytest.mark.parametrize(
        ("token", "device"),
        [("cpu", torch.device("cpu")), ("cuda", torch.device("cuda"))],
    )
    def test_device_token_maps_to_torch_device(
        self, token: str, device: torch.device
    ) -> None:
        assert DeviceType(token).to_torch() == device

    @pytest.mark.parametrize(
        ("token", "dtype"),
        [("float32", torch.float32), ("float64", torch.float64)],
    )
    def test_precision_token_maps_to_torch_dtype(
        self, token: str, dtype: torch.dtype
    ) -> None:
        assert PrecisionType(token).to_torch() is dtype

    @pytest.mark.parametrize(
        ("code", "system"),
        [
            (CoordinateType.Cartesian, CoordinateSystem.CARTESIAN),
            (CoordinateType.Cylindrical, CoordinateSystem.CYLINDRICAL),
        ],
    )
    def test_coordinate_system_from_fluxel_code(
        self, code: int, system: CoordinateSystem
    ) -> None:
        assert CoordinateSystem.from_coordinate_type(code) is system

    @pytest.mark.parametrize(
        ("patch", "direction"),
        [
            (DomainBoundaryPatch.X_MINUS, Direction.XMinus),
            (DomainBoundaryPatch.X_PLUS, Direction.XPlus),
            (DomainBoundaryPatch.Y_MINUS, Direction.YMinus),
            (DomainBoundaryPatch.Y_PLUS, Direction.YPlus),
            (DomainBoundaryPatch.Z_MINUS, Direction.ZMinus),
            (DomainBoundaryPatch.Z_PLUS, Direction.ZPlus),
        ],
    )
    def test_direction_id_matches_fluxel(
        self, patch: DomainBoundaryPatch, direction: Direction
    ) -> None:
        assert patch.direction_id == direction.value

    @pytest.mark.parametrize(
        ("scheme", "vector_form"),
        [
            (DivScheme.GAUSS_VAN_LEER, False),
            (DivScheme.GAUSS_VAN_LEER_V, True),
            (DivScheme.GAUSS_KOREN, False),
            (DivScheme.GAUSS_KOREN_V, True),
            (DivScheme.GAUSS_LINEAR, False),
        ],
    )
    def test_vector_form_follows_v_suffix(
        self, scheme: DivScheme, vector_form: bool
    ) -> None:
        """A trailing ``V`` selects the vector TVD ratio."""
        assert scheme.is_vector_form() is vector_form

    @pytest.mark.parametrize(
        ("scheme", "needs_flux"),
        [
            (DivScheme.GAUSS_LINEAR, False),
            (DivScheme.GAUSS_CUBIC, False),
            (DivScheme.GAUSS_UPWIND, True),
            (DivScheme.GAUSS_VAN_LEER, True),
        ],
    )
    def test_needs_flux_except_central_schemes(
        self, scheme: DivScheme, needs_flux: bool
    ) -> None:
        assert scheme.needs_flux() is needs_flux

    @pytest.mark.parametrize(
        ("scheme", "limited"),
        [
            (DivScheme.GAUSS_LINEAR, False),
            (DivScheme.GAUSS_UPWIND, False),
            (DivScheme.GAUSS_LINEAR_UPWIND, False),
            (DivScheme.GAUSS_LUST, False),
            (DivScheme.GAUSS_VAN_LEER, True),
            (DivScheme.GAUSS_LIMITED_LINEAR, True),
            (DivScheme.GAUSS_KOREN_V, True),
        ],
    )
    def test_only_tvd_and_limited_linear_are_limited(
        self, scheme: DivScheme, limited: bool
    ) -> None:
        assert scheme.is_limited() is limited

    @pytest.mark.parametrize(
        ("scheme", "needs_grad"),
        [
            (DivScheme.GAUSS_LINEAR_UPWIND, True),
            (DivScheme.GAUSS_LUST, True),
            (DivScheme.GAUSS_UPWIND, False),
            (DivScheme.GAUSS_CUBIC, False),
        ],
    )
    def test_needs_grad_for_linear_upwind_and_lust(
        self, scheme: DivScheme, needs_grad: bool
    ) -> None:
        assert scheme.needs_grad() is needs_grad

    @pytest.mark.parametrize(
        ("scheme", "takes_coeff"),
        [
            (DivScheme.GAUSS_LIMITED_LINEAR, True),
            (DivScheme.GAUSS_LIMITED_LINEAR_V, True),
            (DivScheme.GAUSS_VAN_LEER, False),
        ],
    )
    def test_only_limited_linear_takes_a_coefficient(
        self, scheme: DivScheme, takes_coeff: bool
    ) -> None:
        assert scheme.takes_coeff() is takes_coeff

    @pytest.mark.parametrize(
        ("scheme", "corrected"),
        [
            (SnGradScheme.ORTHOGONAL, False),
            (SnGradScheme.UNCORRECTED, False),
            (SnGradScheme.CORRECTED, True),
            (SnGradScheme.LIMITED, True),
        ],
    )
    def test_corrected_and_limited_sn_grad_are_corrected(
        self, scheme: SnGradScheme, corrected: bool
    ) -> None:
        assert scheme.is_corrected() is corrected

    @pytest.mark.parametrize(
        ("scheme", "normal", "harmonic", "corrected"),
        [
            (
                LaplacianScheme.GAUSS_LINEAR_ORTHOGONAL,
                SnGradScheme.ORTHOGONAL,
                False,
                False,
            ),
            (
                LaplacianScheme.GAUSS_HARMONIC_CORRECTED,
                SnGradScheme.CORRECTED,
                True,
                True,
            ),
            (
                LaplacianScheme.GAUSS_LINEAR_LIMITED,
                SnGradScheme.LIMITED,
                False,
                True,
            ),
            (
                LaplacianScheme.GAUSS_HARMONIC_UNCORRECTED,
                SnGradScheme.UNCORRECTED,
                True,
                False,
            ),
        ],
    )
    def test_laplacian_name_encodes_interp_and_sn_grad(
        self,
        scheme: LaplacianScheme,
        normal: SnGradScheme,
        harmonic: bool,
        corrected: bool,
    ) -> None:
        assert scheme.sn_grad is normal
        assert scheme.is_harmonic() is harmonic
        assert scheme.is_corrected() is corrected
