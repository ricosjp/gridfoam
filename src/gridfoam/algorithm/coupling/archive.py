"""Old-time archiving at the start of a transient step.

:class:`OldTimeArchive` and :class:`NoArchive` implement the time-archive
stage of :mod:`gridfoam.algorithm.coupling.interfaces`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import override

from gridfoam.algorithm.coupling.interfaces import ITimeArchive
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.ddt import old_time_levels
from gridfoam.meta.field_names import TEMPERATURE, VELOCITY
from gridfoam.physics.turbulence.state import store_old_time


class NoArchive(ITimeArchive):
    """Steady iterations keep no time history."""

    @override
    def archive(self, state: CouplingState, time: StepTime) -> CouplingState:
        return state


class OldTimeArchive(ITimeArchive):
    """``storeOldTime`` on velocity, flux, temperature and turbulence.

    The archive depth follows each field's ``ddt`` scheme.

    Parameters
    ----------
    scheme : IDiscretization
        ``fvSchemes`` lookup selecting the archive depth.
    temperature : bool, optional
        Archive the temperature when the state carries one.
    """

    def __init__(
        self, scheme: IDiscretization, *, temperature: bool = False
    ) -> None:
        self.scheme = scheme
        self.temperature = temperature

    @override
    def archive(self, state: CouplingState, time: StepTime) -> CouplingState:
        _, dt0 = time.require_transient()
        scheme = self.scheme
        levels = old_time_levels(scheme.ddt_scheme(VELOCITY).scheme)
        velocity = state.velocity.store_old_time(dt0, levels=levels)
        phi = state.phi.store_old_time(dt0, levels=levels)
        temperature = state.temperature
        if self.temperature and temperature is not None:
            levels = old_time_levels(scheme.ddt_scheme(TEMPERATURE).scheme)
            temperature = temperature.store_old_time(dt0, levels=levels)
        turbulence_state = state.turbulence_state
        if turbulence_state is not None:
            turbulence_state = store_old_time(turbulence_state, dt0, scheme)
        return replace(
            state,
            velocity=velocity,
            phi=phi,
            temperature=temperature,
            turbulence_state=turbulence_state,
        )
