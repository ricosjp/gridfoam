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
from gridfoam.core.fields import CellField
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.ddt import old_time_levels
from gridfoam.meta.enums import DdtScheme
from gridfoam.meta.field_names import VELOCITY, FieldName
from gridfoam.physics.turbulence.state import store_old_time


class NoArchive(ITimeArchive):
    """Steady iterations keep no time history."""

    @override
    def archive(self, state: CouplingState, time: StepTime) -> CouplingState:
        return state


class OldTimeArchive(ITimeArchive):
    """``storeOldTime`` on velocity, flux, turbulence and coupled stages.

    The archive depth follows each field's ``ddt`` scheme. Each coupled
    stage archives the fields it owns. Afterwards every Crank-Nicolson
    history in ``state.memories`` is advanced from its archived unknown,
    so the solves of the step only read it.

    Parameters
    ----------
    scheme : IDiscretization
        ``fvSchemes`` lookup selecting the archive depth.
    stages : sequence of ICoupledStage, optional
        Coupled stages whose fields are archived too.
    ddt_corr : bool, optional
        Advance the ``ddtCorr`` history of the velocity as well.
    """

    def __init__(
        self,
        scheme: IDiscretization,
        stages: Sequence[ICoupledStage] = (),
        *,
        ddt_corr: bool = False,
    ) -> None:
        self.scheme = scheme
        self.stages = tuple(stages)
        self.ddt_corr = ddt_corr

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
        return self._advance_memories(state)

    def _advance_memories(self, state: CouplingState) -> CouplingState:
        """Advance each Crank-Nicolson history from its archived unknown."""
        memories = dict(state.memories)
        for name, memory in state.memories.items():
            selection = self.scheme.ddt_scheme(name)
            if selection.scheme is not DdtScheme.CRANK_NICOLSON:
                continue
            unknown = _unknown(state, name)
            if unknown is None:
                continue
            advanced = memory.advance(unknown, selection.oc_coeff)
            if name == VELOCITY and self.ddt_corr:
                advanced = advanced.advance_flux(
                    state.velocity, state.phi, selection.oc_coeff
                )
            memories[name] = advanced
        return replace(state, memories=memories)


def _unknown(state: CouplingState, name: FieldName) -> CellField | None:
    """The velocity, a turbulence field or a named field called ``name``."""
    if name == VELOCITY:
        return state.velocity
    turbulence = state.turbulence_state
    if turbulence is not None:
        transported = turbulence.get(name)
        if transported is not None:
            return transported
    return state.fields.get(name)
