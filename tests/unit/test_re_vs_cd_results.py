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
