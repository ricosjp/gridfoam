"""Force and moment coefficients in a local basis."""

from __future__ import annotations

import pytest
import torch

from gridfoam.post.forces._coord import OrthonormalCoord
from gridfoam.post.forces.coeffs import ForceCoeffs


def _tensor(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def _identity() -> OrthonormalCoord:
    return OrthonormalCoord(
        _tensor(1.0, 0.0, 0.0), _tensor(0.0, 1.0, 0.0), _tensor(0.0, 0.0, 1.0)
    )


def _coefficients(
    force: torch.Tensor,
    moment: torch.Tensor,
    coord: OrthonormalCoord | None = None,
    *,
    force_scale: float = 1.0,
    moment_scale: float = 1.0,
    time: float = 0.0,
) -> ForceCoeffs:
    return ForceCoeffs.from_force_moment(
        time=time,
        force=force,
        moment=moment,
        coord=_identity() if coord is None else coord,
        force_scale=force_scale,
        moment_scale=moment_scale,
    )


class TestNumerics:
    """Loads are projected, scaled, and split over front and rear axles."""

    def test_force_coefficients_are_projection_over_force_scale(self) -> None:
        result = _coefficients(
            _tensor(2.0, 4.0, 6.0), _tensor(0.0, 0.0, 0.0), force_scale=2.0
        )
        assert float(result.Cd) == pytest.approx(1.0)
        assert float(result.Cs) == pytest.approx(2.0)
        assert float(result.Cl) == pytest.approx(3.0)

    def test_moment_coefficients_are_projection_over_moment_scale(self) -> None:
        result = _coefficients(
            _tensor(0.0, 0.0, 0.0), _tensor(3.0, 6.0, 9.0), moment_scale=3.0
        )
        assert float(result.CmRoll) == pytest.approx(1.0)
        assert float(result.CmPitch) == pytest.approx(2.0)
        assert float(result.CmYaw) == pytest.approx(3.0)

    @pytest.mark.parametrize("scale", [0.5, 4.0])
    def test_force_scale_does_not_affect_moment_coefficients(
        self, scale: float
    ) -> None:
        force, moment = _tensor(1.0, 1.0, 1.0), _tensor(1.0, 1.0, 1.0)
        result = _coefficients(
            force, moment, force_scale=scale, moment_scale=1.0
        )
        assert float(result.Cd) == pytest.approx(1.0 / scale)
        assert float(result.CmRoll) == pytest.approx(1.0)

    def test_axle_split_is_half_force_plus_minus_moment(self) -> None:
        result = _coefficients(_tensor(2.0, 4.0, 6.0), _tensor(0.5, 1.0, 1.5))
        assert float(result.Cd_f) == pytest.approx(0.5 * 2.0 + 0.5)
        assert float(result.Cd_r) == pytest.approx(0.5 * 2.0 - 0.5)
        assert float(result.Cs_f) == pytest.approx(0.5 * 4.0 + 1.5)
        assert float(result.Cs_r) == pytest.approx(0.5 * 4.0 - 1.5)
        assert float(result.Cl_f) == pytest.approx(0.5 * 6.0 + 1.0)
        assert float(result.Cl_r) == pytest.approx(0.5 * 6.0 - 1.0)

    def test_rotated_basis_selects_components(self) -> None:
        coord = OrthonormalCoord(
            _tensor(0.0, 1.0, 0.0),
            _tensor(0.0, 0.0, 1.0),
            _tensor(1.0, 0.0, 0.0),
        )
        result = _coefficients(
            _tensor(1.0, 2.0, 3.0), _tensor(4.0, 5.0, 6.0), coord
        )
        assert float(result.Cd) == pytest.approx(2.0)
        assert float(result.Cs) == pytest.approx(3.0)
        assert float(result.Cl) == pytest.approx(1.0)
        assert float(result.CmRoll) == pytest.approx(5.0)
        assert float(result.CmPitch) == pytest.approx(6.0)
        assert float(result.CmYaw) == pytest.approx(4.0)

    def test_time_is_stored_unchanged(self) -> None:
        result = _coefficients(
            _tensor(0.0, 0.0, 0.0), _tensor(0.0, 0.0, 0.0), time=1.25
        )
        assert result.time == 1.25

    def test_gradient_with_respect_to_loads_matches_analytic(self) -> None:
        force = _tensor(1.0, 2.0, 3.0).requires_grad_()
        moment = _tensor(0.0, 0.0, 0.0).requires_grad_()
        result = _coefficients(force, moment, force_scale=2.0)
        (result.Cd + 2.0 * result.Cl_f).backward()
        torch.testing.assert_close(force.grad, _tensor(0.5, 0.0, 0.5))
        torch.testing.assert_close(moment.grad, _tensor(0.0, 2.0, 0.0))
