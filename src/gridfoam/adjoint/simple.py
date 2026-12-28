"""Replayable laminar SIMPLE adapter for stationary adjoint methods."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import final, override

import torch

from gridfoam.adjoint.flow_state import FlowState
from gridfoam.adjoint.interfaces import IFixedPointProblem
from gridfoam.adjoint.state import TensorState
from gridfoam.algorithm.simple import Simple
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.core.fields import CellField, require_boundary
from gridfoam.core.grid.interfaces import IGrid


@dataclass(frozen=True)
class SimpleInputs:
    """Supply the fields and algorithm for one set of SIMPLE parameters.

    Attributes
    ----------
    algorithm : Simple
        Laminar SIMPLE iteration on the prepared grid.
    state : FlowState
        Initial fields and evaluated boundary templates for replay.
    nu_eff : CellField
        Prescribed kinematic viscosity built from the current parameters.
    """

    algorithm: Simple
    state: FlowState
    nu_eff: CellField


@final
class SimpleProblem(IFixedPointProblem):
    """Replay laminar SIMPLE updates on a fixed grid for an adjoint solve.

    Parameters
    ----------
    grid : IGrid
        Shared geometry and face ordering for every replay.
    setup : callable
        Build fresh :class:`SimpleInputs` from a tuple of parameter tensors.
        The callback also runs during backward with detached parameter
        leaves. Reuse the grid, discretization and linear solvers. Rebuild
        parameter-dependent fields without running a solve or changing a
        simulation.

    Notes
    -----
    This adapter supports steady laminar flow. Turbulence transport, heat,
    radiation, user equations and transient algorithms require additional
    state.
    """

    def __init__(
        self, grid: IGrid, setup: Callable[[TensorState], SimpleInputs]
    ) -> None:
        self.grid = grid
        self.setup = setup

    def _inputs(self, parameters: TensorState) -> SimpleInputs:
        inputs = self.setup(parameters)
        iteration = inputs.algorithm.iteration
        if iteration.turbulence is not None or iteration.coupled:
            raise NotImplementedError(
                "SimpleProblem currently supports model-free laminar flow"
            )
        if inputs.state.velocity.grid is not self.grid:
            raise ValueError(
                "SimpleProblem requires a fixed grid; setup changed it"
            )
        if inputs.nu_eff.grid is not self.grid:
            raise ValueError("viscosity and flow state must share one grid")
        return inputs

    @override
    def initial_state(self, parameters: TensorState) -> TensorState:
        return self._inputs(parameters).state.tensors()

    @override
    def step(self, state: TensorState, parameters: TensorState) -> TensorState:
        inputs = self._inputs(parameters)
        flow = inputs.state.with_tensors(state)
        result = inputs.algorithm.step(
            CouplingState(
                flow.velocity, flow.pressure, flow.phi, inputs.nu_eff
            ),
            StepTime.steady(),
        )
        updated = result.state
        next_state = FlowState(updated.velocity, updated.pressure, updated.phi)
        for previous, current in (
            (flow.velocity, updated.velocity),
            (flow.pressure, updated.pressure),
        ):
            if not torch.equal(
                require_boundary(previous).fixed_cells,
                require_boundary(current).fixed_cells,
            ):
                raise ValueError(
                    "SIMPLE boundary cell constraints changed during replay"
                )
        failed = [
            record.name
            for record in result.records
            if not record.performance.converged
        ]
        if failed:
            raise RuntimeError(
                f"SIMPLE linear solves did not converge: {failed}"
            )
        return next_state.tensors()

    def reconstruct(
        self, state: TensorState, parameters: TensorState
    ) -> FlowState:
        """Recover fields for region statistics, forces or other losses.

        Parameters
        ----------
        state : TensorState
            Packed flow state to unpack.
        parameters : TensorState
            Inputs passed to setup for the field templates.

        Returns
        -------
        FlowState
            Velocity, pressure and flux for a loss evaluation.

        Raises
        ------
        TypeError
            Setup did not bind a Simple algorithm.
        ValueError
            Setup changed the grid, or viscosity uses another grid.
        """
        return self._inputs(parameters).state.with_tensors(state)
