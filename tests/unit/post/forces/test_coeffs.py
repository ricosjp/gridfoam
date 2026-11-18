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

    def test_force_projection_and_scaling(self) -> None:
        result = _coefficients(
            _tensor(2.0, 4.0, 6.0), _tensor(0.0, 0.0, 0.0), force_scale=2.0
        )
        assert float(result.Cd) == pytest.approx(1.0)
        assert float(result.Cs) == pytest.approx(2.0)
        assert float(result.Cl) == pytest.approx(3.0)

    def test_moment_projection_and_scaling(self) -> None:
        result = _coefficients(
            _tensor(0.0, 0.0, 0.0), _tensor(3.0, 6.0, 9.0), moment_scale=3.0
        )
        assert float(result.CmRoll) == pytest.approx(1.0)
        assert float(result.CmPitch) == pytest.approx(2.0)
        assert float(result.CmYaw) == pytest.approx(3.0)

    @pytest.mark.parametrize("scale", [0.5, 4.0])
    def test_scales_are_independent(self, scale: float) -> None:
        force, moment = _tensor(1.0, 1.0, 1.0), _tensor(1.0, 1.0, 1.0)
        result = _coefficients(
            force, moment, force_scale=scale, moment_scale=1.0
        )
        assert float(result.Cd) == pytest.approx(1.0 / scale)
        assert float(result.CmRoll) == pytest.approx(1.0)

    def test_axle_split(self) -> None:
        result = _coefficients(_tensor(2.0, 4.0, 6.0), _tensor(0.5, 1.0, 1.5))
        assert float(result.Cd_f) == pytest.approx(0.5 * 2.0 + 0.5)
        assert float(result.Cd_r) == pytest.approx(0.5 * 2.0 - 0.5)
        assert float(result.Cs_f) == pytest.approx(0.5 * 4.0 + 1.5)
        assert float(result.Cs_r) == pytest.approx(0.5 * 4.0 - 1.5)
        assert float(result.Cl_f) == pytest.approx(0.5 * 6.0 + 1.0)
        assert float(result.Cl_r) == pytest.approx(0.5 * 6.0 - 1.0)

    def test_axle_coefficients_sum_to_total(self) -> None:
        result = _coefficients(_tensor(1.0, -2.0, 3.0), _tensor(-0.4, 0.6, 0.8))
        for total, front, rear in (
            (result.Cd, result.Cd_f, result.Cd_r),
            (result.Cl, result.Cl_f, result.Cl_r),
            (result.Cs, result.Cs_f, result.Cs_r),
        ):
            assert float(front + rear) == pytest.approx(float(total))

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

    def test_gradient_reaches_loads(self) -> None:
        force = _tensor(1.0, 2.0, 3.0).requires_grad_()
        moment = _tensor(0.0, 0.0, 0.0).requires_grad_()
        result = _coefficients(force, moment, force_scale=2.0)
        (result.Cd + 2.0 * result.Cl_f).backward()
        torch.testing.assert_close(force.grad, _tensor(0.5, 0.0, 0.5))
        torch.testing.assert_close(moment.grad, _tensor(0.0, 2.0, 0.0))
