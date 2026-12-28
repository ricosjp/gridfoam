"""Check reference quantities independently of expensive CFD runs."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from validations.flow.ahmed_body.run import read_history
from validations.flow.cylinder_shedding.run import _period
from validations.flow.oscillating_cylinder.run import fit
from validations.turbulence.channel.run import wall_profile
from verifications.order.abc.run import exact
from verifications.order.taylor_green.run import _pressure, _velocity


def test_taylor_green_convection_balances_pressure() -> None:
    """Use a non-symmetric point so neither gradient vanishes."""
    x = torch.tensor([[0.3, 0.7, 0.1]], dtype=torch.float64, requires_grad=True)
    velocity = _velocity(x, 0.4, 0.1)
    pressure = _pressure(x, 0.4, 0.1)
    gradient = torch.autograd.grad(pressure.sum(), x)[0]
    for i in range(2):
        derivative = torch.autograd.grad(velocity[0, i], x, retain_graph=True)[
            0
        ]
        residual = (derivative * velocity).sum() + gradient[0, i]
        assert abs(float(residual.detach())) < 1e-12


@pytest.mark.parametrize("cycles", [1, 5, 6])
def test_only_complete_lift_periods_count(cycles: int) -> None:
    """A crossing at either end is needed to measure each period."""
    time = np.arange(20 * cycles)
    period, intervals = _period(time, np.sin(2 * math.pi * (time / 20 - 0.09)))
    assert intervals == cycles - 1
    assert period == pytest.approx(20.0) if intervals else math.isinf(period)


def test_abc_velocity_is_solenoidal_and_beltrami() -> None:
    """Check the curl identity behind the analytic pressure balance."""

    point = torch.tensor([0.4, 1.1, 2.2], dtype=torch.float64)
    jacobian = torch.autograd.functional.jacobian(
        lambda x: exact(x[None], 0.25)[0][0], point
    )
    i, j = [2, 0, 1], [1, 2, 0]
    velocity, pressure = exact(point[None], 0.25)
    assert float(jacobian.trace()) == pytest.approx(0)
    torch.testing.assert_close(jacobian[i, j] - jacobian[j, i], velocity[0])
    torch.testing.assert_close(-2 * pressure, velocity.square().sum(1))


def test_oscillatory_force_removes_displaced_fluid() -> None:
    """The accelerated stream adds one to the body added-mass coefficient."""

    phase = np.linspace(0, 2 * math.pi, 100, endpoint=False)
    speed = np.sin(phase)
    acceleration = (2 * math.pi / 5) * np.cos(phase)
    force = 1.9 * speed * abs(speed) + 2.3 * math.pi / 2 * acceleration
    drag, inertia, fitted = fit(phase, force)
    assert drag == pytest.approx(1.9)
    assert inertia == pytest.approx(1.3)
    np.testing.assert_allclose(fitted, force, atol=1e-13)
    with pytest.raises(ValueError, match="both components"):
        fit(np.zeros(3), np.ones(3))


def test_dns_profile_includes_stations_near_the_centerline() -> None:
    """Both walls contribute at each distance, even far from the wall."""
    distance = torch.tensor([0.1, 0.3, 0.5, 0.5, 0.3, 0.1])
    speed = torch.tensor([0.16, 0.32, 0.64, 0.96, 0.64, 0.16])
    y_plus, u_plus = wall_profile(distance, speed, nu=0.016)
    np.testing.assert_allclose(y_plus, [1, 3, 5], rtol=1e-6)
    np.testing.assert_allclose(u_plus, [1, 3, 5], rtol=1e-6)


@pytest.mark.parametrize(
    "steps, invalid", [(49, None), (50, "nan"), (51, "gap"), (50, None)]
)
def test_ahmed_history_requires_a_complete_window(
    tmp_path: Path, steps: int, invalid: str | None
) -> None:
    """A short, nonfinite or interrupted history cannot define the mean."""
    history = tmp_path / "history.csv"
    samples = np.column_stack((np.arange(steps), np.full(steps, 0.5)))
    if invalid == "nan":
        samples[25, 1] = np.nan
    if invalid == "gap":
        samples[25, 0] += 1
    np.savetxt(history, samples, delimiter=",", header="time,Cd", comments="")
    if invalid or steps < 50:
        with pytest.raises(ValueError, match="consecutive"):
            read_history(history)
    else:
        _, drag = read_history(history)
        assert np.mean(drag) == pytest.approx(0.5)
