"""Old-time archiving at the start of a transient step.

:class:`OldTimeArchive` and :class:`NoArchive` implement the time-archive
stage of :mod:`gridfoam.algorithm.coupling.interfaces`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import override

from gridfoam.algorithm.coupling.interfaces import ICoupledStage, ITimeArchive
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.ddt import old_time_levels
from gridfoam.meta.field_names import VELOCITY
from gridfoam.physics.turbulence.state import store_old_time


class NoArchive(ITimeArchive):
    """Steady iterations keep no time history."""

    @override
    def archive(self, state: CouplingState, time: StepTime) -> CouplingState:
        return state


class OldTimeArchive(ITimeArchive):
    """``storeOldTime`` on velocity, flux, turbulence and coupled stages.

    The archive depth follows each field's ``ddt`` scheme. Each coupled
    stage archives the fields it owns.

    Parameters
    ----------
    scheme : IDiscretization
        ``fvSchemes`` lookup selecting the archive depth.
    stages : sequence of ICoupledStage, optional
        Coupled stages whose fields are archived too.
    """

    def __init__(
        self, scheme: IDiscretization, stages: Sequence[ICoupledStage] = ()
    ) -> None:
        self.scheme = scheme
        self.stages = tuple(stages)

    @override
    def archive(self, state: CouplingState, time: StepTime) -> CouplingState:
        _, dt0 = time.require_transient()
        levels = old_time_levels(self.scheme.ddt_scheme(VELOCITY).scheme)
        turbulence_state = state.turbulence_state
        if turbulence_state is not None:
            turbulence_state = store_old_time(
                turbulence_state, dt0, self.scheme
            )
        state = replace(
            state,
            velocity=state.velocity.store_old_time(dt0, levels=levels),
            phi=state.phi.store_old_time(dt0, levels=levels),
            turbulence_state=turbulence_state,
        )
        for stage in self.stages:
            state = stage.archive(state, time)
        return state
