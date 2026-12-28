"""Exercise admissibility independently of a CFD run."""

from dataclasses import replace

import numpy as np
import pytest
from experiments.re_vs_cd.results import Sample, assess, reference


def steady(n: int = 101) -> list[Sample]:
    return [Sample(i, 3.0, 1.0, 2.0, 0.0, 1e-9, 1e-9) for i in range(1, n + 1)]


def test_steady_requires_a_complete_stable_window_and_both_residuals():
    history = steady()
    assert assess(history).status == "converged"
    assert not assess(history[1:]).accepted
    for key in ("u", "p"):
        large = replace(history[-1], **{key: 1e-5})
        assert not assess(history[:-1] + [large]).accepted
    history[5] = replace(history[5], cd=3.2, pressure=1.2)
    assert assess(history).status == "drifting Cd"


def test_bad_history_cannot_silently_qualify():
    history = steady()
    for bad in ({"t": 100}, {"u": np.nan}, {"pressure": 0}):
        with pytest.raises(ValueError):
            assess(history[:-1] + [replace(history[-1], **bad)])


def shedding(period: float = 6.0, growth: float = 0.0) -> list[Sample]:
    return [
        Sample(
            t,
            p + 0.5,
            p,
            0.5,
            (0.3 + growth * t) * np.sin(2 * np.pi * t / period),
            0.1,
            0.2,
        )
        for t in np.arange(0.05, 120.01, 0.05)
        for p in [0.8 + 0.1 * np.cos(4 * np.pi * t / period)]
    ]


def test_mean_is_over_full_cycles_after_startup():
    history = shedding()
    result = assess(history, transient=True)
    assert result.status == "periodic"
    assert result.cycles >= 5
    assert result.st == pytest.approx(1 / 6, rel=1e-4)
    assert result.cd == pytest.approx(1.3, abs=1e-5)
    assert result.pressure == pytest.approx(0.8, abs=1e-5)
    assert result.viscous == pytest.approx(0.5)
    assert not assess(history[:600], transient=True).accepted
    assert not assess(shedding(12), transient=True).accepted
    assert not assess(shedding(growth=0.04), transient=True).accepted
    assert not assess(steady(120), transient=True).accepted


def test_reference_domains():
    assert reference("sphere", 10) == pytest.approx(4.25839)
    assert reference("sphere", 100) == pytest.approx(1.087017)
    assert reference("sphere", 300) is None
    assert reference("cylinder", 10) == pytest.approx(2.672, abs=1e-3)
    assert reference("cube", 10) is None


def test_gaps_cannot_pass_as_a_complete_window():
    with pytest.raises(ValueError, match="Empty"):
        assess([])
    with pytest.raises(ValueError, match="spacing"):
        assess(steady(30) + steady(103)[32:])


def test_reference_edges():
    assert reference("sphere", 0.001) == pytest.approx(24004.5)
    assert reference("sphere", 260) == pytest.approx(
        24 / 260 * (1 + 0.1935 * 260**0.6305)
    )
    assert reference("cylinder", 100) == pytest.approx(1.44899658)


def test_steady_tolerance_includes_both_window_edges():
    last = Sample(103, 1000, 500, 500, 0, 1e-8, 1e-8)
    h = [replace(last, t=i) for i in range(1, 104)]
    h[0] = replace(h[0], cd=1200, pressure=700, u=1)
    h[2] = replace(h[2], cd=1001, pressure=501)
    assert assess(h).accepted
    h[2] = replace(h[2], cd=1001.1, pressure=501.1)
    assert not assess(h).accepted
    assert not assess(
        [replace(r, cd=0, pressure=0, viscous=0) for r in h]
    ).accepted
    assert assess(steady(1)).status == "short history"
    with pytest.raises(ValueError, match="increasing"):
        assess(h[:1] * 2)


def test_five_periods_are_enough():
    assert assess(shedding(7), transient=True).cycles == 5
    assert assess(shedding(7), transient=True).accepted


@pytest.mark.parametrize(
    "re,expected", [(0.01, 2404.56181), (5, 7.0330294), (20, 2.7351882)]
)
def test_sphere_branch_limits(re: float, expected: float):
    assert reference("sphere", re) == pytest.approx(expected)


def test_stability_scales_with_the_final_positive_drag():
    h = [Sample(i, 0.5, 0.2, 0.3, 0.0, 0.0, 0.0) for i in range(1, 104)]
    assert assess(h[:2]).status == "short history"
    assert assess(h).accepted
    # A startup spike is outside the window and must not set the scale.
    h[0] = replace(h[0], cd=1000.0, pressure=999.7)
    h[1] = replace(h[1], cd=-1.0, pressure=-1.3)
    assert assess(h).accepted
    h[2] = replace(h[2], cd=0.501, pressure=0.201)
    assert not assess(h).accepted
