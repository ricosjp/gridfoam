"""Stages of one pressure–velocity coupling iteration.

A transient algorithm first archives old time levels once per step::

    ITimeArchive.archive         flow, turbulence, then each ICoupledStage

Each outer iteration then calls, in this order::

    ITurbulenceModel.momentum_viscosity   effective viscosity for momentum
    IMomentumPredictor.predict            relaxed momentum matrix and predictor
    ICoupledStage.solve                   temperature, radiation, scalars ...
    IPressureCorrector.correct            pressure equations and flux correction
    (after-pressure hook)
    ITurbulenceModel.correct              when the TurbulencePolicy allows it

Each :class:`IBodyForce`, such as buoyancy, adds its force inside the
predictor and the pressure corrector.

Every stage returns new fields instead of mutating its input state, so a
step can be replayed for fixed-point adjoints.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

from jaxtyping import Float
from torch import Tensor

from gridfoam.algorithm.result import FlowStep, Prediction, StageResult
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.context import SolvePass
from gridfoam.fv.matrix import FvMatrix


class TurbulencePolicy(StrEnum):
    """When an outer iteration corrects the turbulence model."""

    EVERY_ITERATION = "every_iteration"
    """Correct after every pressure correction."""
    FINAL_ONLY = "final_only"
    """Correct only on the final outer iteration (``turbOnFinalIterOnly``)."""


class ITimeArchive(ABC):
    """Store old time levels once at the start of a step."""

    @abstractmethod
    def archive(self, state: CouplingState, time: StepTime) -> CouplingState:
        """Return the state with its transported fields archived.

        Parameters
        ----------
        state : CouplingState
            Fields at the end of the previous step.
        time : StepTime
            Step widths; ``dt0`` is stored with the archived level.

        Returns
        -------
        CouplingState
            State whose transported fields carry ``old_time``.
        """


class IMomentumPredictor(ABC):
    """Assemble the momentum matrix and optionally solve the predictor."""

    @abstractmethod
    def predict(
        self,
        state: CouplingState,
        time: StepTime,
        solve_pass: SolvePass,
    ) -> Prediction:
        """Assemble momentum on the current flux and predict velocity.

        Parameters
        ----------
        state : CouplingState
            Fields after the viscosity stage.
        time : StepTime
            Step widths; ``dt=None`` omits the time derivative.
        solve_pass : SolvePass
            ``Final`` entries and the differentiation of the solves.

        Returns
        -------
        Prediction
            Predicted velocity, relaxed matrix and solve records.
        """


class ICoupledStage(ABC):
    """Fields solved on the predicted flow, before the pressure equation.

    Temperature with radiation is one such stage; a passive scalar or a
    species would be another. A stage keeps its fields in
    ``CouplingState.fields`` and ``fluxes`` under their own names and
    archives them itself, so adding one changes neither the state nor
    the algorithms.
    """

    @abstractmethod
    def archive(self, state: CouplingState, time: StepTime) -> CouplingState:
        """Store the old time levels of this stage's fields.

        Called once at the start of a transient step. A stage without a
        time derivative returns ``state`` unchanged.

        Parameters
        ----------
        state : CouplingState
            Fields at the end of the previous step.
        time : StepTime
            Step widths; ``dt0`` is stored with the archived level.

        Returns
        -------
        CouplingState
            State whose fields of this stage carry ``old_time``.
        """

    @abstractmethod
    def solve(
        self,
        state: CouplingState,
        time: StepTime,
        solve_pass: SolvePass,
    ) -> StageResult:
        """Return the state with this stage's fields solved.

        Parameters
        ----------
        state : CouplingState
            Fields after the momentum predictor and earlier stages.
        time : StepTime
            Step widths; ``dt=None`` omits the time derivative.
        solve_pass : SolvePass
            ``Final`` entries and the differentiation of the solves.

        Returns
        -------
        StageResult
            State with the solved fields, and this stage's solve records.
        """


class IPressureCorrector(ABC):
    """Solve the pressure equations on a frozen momentum matrix."""

    @abstractmethod
    def correct(
        self,
        state: CouplingState,
        matrix: FvMatrix,
        time: StepTime,
        solve_pass: SolvePass,
    ) -> FlowStep:
        """Correct pressure, flux and velocity.

        Parameters
        ----------
        state : CouplingState
            Fields after the coupled stages.
        matrix : FvMatrix
            Relaxed momentum operator from the predictor.
        time : StepTime
            Step widths used by ``ddtCorr``.
        solve_pass : SolvePass
            ``Final`` entries and the differentiation of the solves.

        Returns
        -------
        FlowStep
            Corrected velocity, pressure and flux with the pressure solves.
        """


@dataclass(frozen=True)
class BodyForceFlux:
    """Body-force contribution to the predicted flux of one corrector.

    Attributes
    ----------
    flux : FaceField
        Flux added to ``phiHbyA``, already scaled by ``interpolate(rAtU)``;
        OpenFOAM ``phig`` for buoyancy.
    force : Tensor
        Cell body force reconstructed from the unscaled face flux; the
        corrector adds ``rAtU * force`` back to the corrected velocity.
    """

    flux: FaceField
    force: Float[Tensor, "C 3"]


class IBodyForce(ABC):
    """External force per unit mass on the right-hand side of momentum.

    The force enters in two forms. The predictor adds
    :meth:`momentum_source` to the solved momentum matrix only, so the
    pressure equation still sees ``A`` and ``H`` without it. The pressure
    corrector adds the face form from :meth:`flux` to ``phiHbyA``, so the
    force and the pressure gradient balance face by face (OpenFOAM
    ``phig``), and adds its reconstruction back to the velocity.

    Each reads the state it is given: the predictor sees the fields of the
    previous iteration and the corrector those the coupled stages have just
    solved, as in OpenFOAM ``buoyantBoussinesqPimpleFoam``. Several forces
    add up.
    """

    @abstractmethod
    def momentum_source(
        self, state: CouplingState
    ) -> Float[Tensor, "C 3"] | None:
        """Cell body force per unit mass for the momentum predictor.

        Parameters
        ----------
        state : CouplingState
            Fields before the momentum predictor.

        Returns
        -------
        Tensor or None
            Force, or ``None`` when ``state`` lacks the field that drives
            it.
        """

    @abstractmethod
    def flux(
        self, state: CouplingState, r_at_u: CellField
    ) -> BodyForceFlux | None:
        """Face form of the force and its reconstruction for the corrector.

        Parameters
        ----------
        state : CouplingState
            Fields after the coupled stages.
        r_at_u : CellField
            Pressure diffusivity, ``rAU`` or SIMPLEC ``rAtU``.

        Returns
        -------
        BodyForceFlux or None
            Flux and force, or ``None`` when ``state`` lacks the field that
            drives it.
        """
