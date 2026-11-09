"""Replayable laminar SIMPLE adapter for stationary adjoint methods."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import override

import torch

from gridfoam.adjoint.flow_state import FlowState
from gridfoam.adjoint.interfaces import IFixedPointProblem, TensorState
from gridfoam.algorithm.coupling.energy import NoEnergy
from gridfoam.algorithm.interfaces import IFlowAlgorithm
from gridfoam.algorithm.simple import Simple
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.core.fields import CellField, require_boundary
from gridfoam.core.grid.interface import IGrid


@dataclass(frozen=True)
class SimpleInputs:
    """One parameter binding of a SIMPLE problem on an existing grid.

    ``state`` supplies initial fields and evaluated boundary templates.
    Build parameter-dependent boundary conditions and viscosity from the
    tensors passed to the setup function. A model-free Simple uses
    ``nu_eff`` directly as its prescribed laminar viscosity.
    """

    algorithm: IFlowAlgorithm
    state: FlowState
    nu_eff: CellField | float


class SimpleProblem(IFixedPointProblem):
    """Fixed-grid laminar SIMPLE, including all conservative flux blocks.

    ``setup(parameters)`` returns a fresh binding of algorithm dependencies
    and field templates on ``grid``; it must not run a solver or mutate a
    Simulation. The same callback runs during backward with detached local
    parameter leaves. Reuse the grid, discretization and linear solvers,
    and rebuild only tensors/objects that depend on the parameters.

    Transported turbulence, heat/radiation, user-equation callbacks and
    transient algorithms need extended problem state and are not silently
    treated as frozen closures by this adapter.
    """

    def __init__(
        self, grid: IGrid, setup: Callable[[TensorState], SimpleInputs]
    ) -> None:
        self.grid = grid
        self.setup = setup

    def _inputs(self, parameters: TensorState) -> SimpleInputs:
        inputs = self.setup(parameters)
        algorithm = inputs.algorithm
        if not isinstance(algorithm, Simple):
            raise TypeError("SimpleProblem requires a Simple algorithm")
        iteration = algorithm.iteration
        if iteration.turbulence is not None or not isinstance(
            iteration.energy, NoEnergy
        ):
            raise NotImplementedError(
                "SimpleProblem currently supports model-free laminar flow"
            )
        if inputs.state.velocity.grid is not self.grid:
            raise ValueError(
                "SimpleProblem requires a fixed grid; setup changed it"
            )
        if (
            isinstance(inputs.nu_eff, CellField)
            and inputs.nu_eff.grid is not self.grid
        ):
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
            for record in result.performances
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
