"""Pressure settings each driver selects."""

from __future__ import annotations

from gridfoam.algorithm.coupling.corrector import (
    Consistency,
    PressureOptions,
)
from gridfoam.meta.config import FvSolutionConfig

_SOLVERS = {"p": {"solver": "PCG", "preconditioner": "DIC", "tolerance": 1e-8}}


def _algorithms(entries: dict[str, object]) -> FvSolutionConfig:
    return FvSolutionConfig.model_validate({"solvers": _SOLVERS, **entries})


class TestNumerics:
    def test_simple_relaxes_one_corrector_without_ddt_corr(self) -> None:
        config = _algorithms({"SIMPLE": {"consistent": True}}).SIMPLE
        assert config is not None
        assert PressureOptions.for_simple(config) == PressureOptions(
            n_correctors=1,
            relax_pressure=True,
            ddt_corr=False,
            consistency=Consistency.SIMPLEC,
            always_final=False,
        )

    def test_pimple_without_consistent_uses_rau(self) -> None:
        config = _algorithms({"PIMPLE": {"consistent": False}}).PIMPLE
        assert config is not None
        options = PressureOptions.for_pimple(config)
        assert options.consistency is Consistency.NONE

    def test_piso_is_unrelaxed_and_always_final(self) -> None:
        config = _algorithms({"PISO": {"nCorrectors": 3}}).PISO
        assert config is not None
        assert PressureOptions.for_piso(config) == PressureOptions(
            n_correctors=3,
            relax_pressure=False,
            ddt_corr=True,
            consistency=Consistency.NONE,
            always_final=True,
        )

    def test_pimple_floors_simplec_and_follows_ddt_corr(self) -> None:
        config = _algorithms(
            {"PIMPLE": {"nCorrectors": 2, "ddtCorr": False, "consistent": True}}
        ).PIMPLE
        assert config is not None
        assert PressureOptions.for_pimple(config) == PressureOptions(
            n_correctors=2,
            relax_pressure=True,
            ddt_corr=False,
            consistency=Consistency.FLOORED_SIMPLEC,
            always_final=False,
        )
