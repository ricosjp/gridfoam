"""Contracts for differentiable stationary problems.

A problem exposes an explicit tensor state. A method solves that problem
and attaches the sensitivity calculation. Algorithms keep their own steps.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from torch import Tensor

from gridfoam.adjoint.result import AdjointResult

type TensorState = tuple[Tensor, ...]


class IAdjointProblem(ABC):
    """A parameterized problem with an explicit tensor state.

    Every differentiated input must be passed through ``parameters``.
    Implementations must rebuild parameter-dependent values from these
    arguments, without capturing their autograd graphs in mutable objects.
    """

    @abstractmethod
    def initial_state(self, parameters: TensorState) -> TensorState:
        """Return the initial numerical state for the supplied parameters.

        Parameters
        ----------
        parameters : TensorState
            Differentiated inputs from which the state is rebuilt.

        Returns
        -------
        TensorState
            Initial numerical state.
        """
        ...


class IFixedPointProblem(IAdjointProblem):
    """Stationary iteration ``x_next = F(x, parameters)``.

    Calls must be repeatable with no hidden evolving state. The grid,
    tensor shapes and iteration policy stay fixed throughout one solve.
    """

    @abstractmethod
    def step(self, state: TensorState, parameters: TensorState) -> TensorState:
        """Evaluate one complete iteration without mutating the input state.

        Parameters
        ----------
        state : TensorState
            Numerical state at the start of the iteration.
        parameters : TensorState
            Differentiated inputs, without mutating the input state.

        Returns
        -------
        TensorState
            State after one complete iteration.
        """
        ...


class IAdjointMethod(ABC):
    """Differentiable solve; the flow algorithm keeps its own step."""

    @abstractmethod
    def solve(
        self, problem: IAdjointProblem, parameters: TensorState
    ) -> AdjointResult:
        """Solve the problem and attach its sensitivity calculation.

        Parameters
        ----------
        problem : IAdjointProblem
            Problem whose state and iteration are solved.
        parameters : TensorState
            Differentiated inputs passed to the problem.

        Returns
        -------
        AdjointResult
            Solved state and the attached sensitivity calculation.
        """
        ...
