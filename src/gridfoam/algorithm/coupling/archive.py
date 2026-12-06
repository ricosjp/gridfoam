"""Old-time archiving at the start of a transient step.

:class:`OldTimeArchive` and :class:`NoArchive` implement the time-archive
stage of :mod:`gridfoam.algorithm.coupling.interfaces`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import final, override

from gridfoam.algorithm.coupling.interfaces import ICoupledStage, ITimeArchive
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.core.fields import CellField
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.ddt import old_time_levels
from gridfoam.meta.field_names import VELOCITY, FieldName
from gridfoam.physics.turbulence.state import store_old_time


@final
class NoArchive(ITimeArchive):
    """Steady iterations keep no time history."""

    @override
    def archive(self, state: CouplingState, time: StepTime) -> CouplingState:
        return state


@final
class OldTimeArchive(ITimeArchive):
    """``storeOldTime`` on velocity, flux, turbulence and coupled stages.

    The archive depth follows each field's ``ddt`` scheme. Each coupled
    stage archives the fields it owns. Afterwards the Crank-Nicolson
    history of every unknown whose old level this call changed is
    advanced, so the solves of the step only read it. Histories of fields
    archived elsewhere, such as user scalars, are left to their owner;
    see :class:`~gridfoam.equation.context.TimeHistory` for who advances
    what.

    Parameters
    ----------
    scheme : IDiscretization
        ``fvSchemes`` lookup selecting the archive depth.
    stages : sequence of ICoupledStage, optional
        Coupled stages whose fields are archived too.
    ddt_corr : bool, optional
        Advance the Crank-Nicolson ``ddtCorr`` history of ``U`` and
        ``phi`` as well.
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
        before = {
            name: _old_level(state, name) for name in state.history.memories
        }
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
        return self._advance_memories(state, before)

    def _advance_memories(
        self,
        state: CouplingState,
        before: Mapping[FieldName, CellField | None],
    ) -> CouplingState:
        """Advance the history of each unknown archived since ``before``."""
        history = state.history
        for name in state.history.memories:
            unknown = _unknown(state, name)
            if unknown is not None and unknown.old_time is not before[name]:
                history = history.advance(unknown, self.scheme.ddt_scheme(name))
        if self.ddt_corr:
            history = history.advance_ddt_corr(
                state.velocity, state.phi, self.scheme.ddt_scheme(VELOCITY)
            )
        return replace(state, history=history)


def _old_level(state: CouplingState, name: FieldName) -> CellField | None:
    """Return the stored old level of the unknown ``name``, if any."""
    unknown = _unknown(state, name)
    return None if unknown is None else unknown.old_time


def _unknown(state: CouplingState, name: FieldName) -> CellField | None:
    """Find the velocity, turbulence field or named field ``name``."""
    if name == VELOCITY:
        return state.velocity
    turbulence = state.turbulence_state
    if turbulence is not None:
        transported = turbulence.get(name)
        if transported is not None:
            return transported
    return state.fields.get(name)
