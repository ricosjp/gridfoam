"""Corrector stage: HbyA, pressure Poisson, velocity update.

Runs ``nCorrectors`` times on one frozen momentum matrix.  OpenFOAM
boundary constraints such as ``constrainHbyA`` come from
:mod:`gridfoam.algorithm.support`. :class:`PressureCorrector` implements
the pressure stage of :mod:`gridfoam.algorithm.coupling.interfaces`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import override

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.algorithm.coupling.interfaces import IPressureCorrector
from gridfoam.algorithm.result import FlowStep
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.algorithm.support.hby_a import constrain_hby_a
from gridfoam.algorithm.support.phi import adjust_phi, needs_reference
from gridfoam.algorithm.support.pressure import constrain_pressure
from gridfoam.boundary.conditions.basic import ZeroGradientBC
from gridfoam.boundary.correct import (
    apply_fixed_cells,
    correct_boundary,
    correct_inlet_outlet,
)
from gridfoam.core.fields import CellField, FaceField, require_boundary
from gridfoam.equation.context import SolverContext
from gridfoam.equation.solve import find_relaxation_factor
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.interpolate import interpolate
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.fv.operators.div import gauss_div
from gridfoam.fv.operators.flux import flux
from gridfoam.fv.operators.laplacian import boundary_flux
from gridfoam.fv.operators.reconstruct import reconstruct
from gridfoam.linalg.performance import SolveRecord
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import (
    BoussinesqConfig,
    PIMPLEAlgorithm,
    PISOAlgorithm,
    RelaxationFactorsConfig,
    SIMPLEAlgorithm,
)
from gridfoam.meta.enums import EquationName, SolverGradMode
from gridfoam.meta.field_names import (
    PHI,
    PHI_HBY_A,
    PRESSURE,
    RATU,
    RAU,
    TEMPERATURE,
    VELOCITY,
    FieldName,
)
from gridfoam.meta.term_names import OperatorWeights, buoyancy_name
from gridfoam.physics.heat.buoyancy import hydrostatic_flux, pressure_flux
from gridfoam.utils.broadcast import broadcast_to
from gridfoam.utils.dimensions import assert_compatible, dimTime

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PressureOptions:
    """How one pressure–velocity algorithm corrects pressure.

    The three drivers differ only in these settings; the factories spell
    out each choice next to its OpenFOAM solver.

    Attributes
    ----------
    n_correctors : int
        Pressure equations per outer iteration.
    relax_pressure : bool
        Relax pressure after the non-orthogonal loop.
    ddt_corr : bool
        Add ``ddtCorr`` to the predicted flux.
    consistent : bool
        Use the SIMPLEC ``rAtU``.
    floor_consistent : bool
        Keep the SIMPLEC coefficient at least ``0.1 A``.
    always_final : bool
        Use ``Final`` solvers regardless of the outer iteration (PISO).
    """

    n_correctors: int = 1
    relax_pressure: bool = True
    ddt_corr: bool = False
    consistent: bool = False
    floor_consistent: bool = False
    always_final: bool = False

    @classmethod
    def for_simple(cls, config: SIMPLEAlgorithm) -> PressureOptions:
        """``simpleFoam``: one relaxed corrector, optional SIMPLEC.

        Parameters
        ----------
        config : SIMPLEAlgorithm
            ``consistent`` selects SIMPLEC.

        Returns
        -------
        PressureOptions
            The SIMPLE settings.
        """
        return cls(consistent=config.consistent)

    @classmethod
    def for_piso(cls, config: PISOAlgorithm) -> PressureOptions:
        """``pisoFoam``: unrelaxed correctors with ``ddtCorr``.

        Parameters
        ----------
        config : PISOAlgorithm
            ``nCorrectors``.

        Returns
        -------
        PressureOptions
            The PISO settings.
        """
        return cls(
            n_correctors=config.n_correctors,
            relax_pressure=False,
            ddt_corr=True,
            always_final=True,
        )

    @classmethod
    def for_pimple(cls, config: PIMPLEAlgorithm) -> PressureOptions:
        """``pimpleFoam``: relaxed correctors, floored SIMPLEC.

        Parameters
        ----------
        config : PIMPLEAlgorithm
            ``nCorrectors``, ``ddtCorr`` and ``consistent``.

        Returns
        -------
        PressureOptions
            The PIMPLE settings.
        """
        return cls(
            n_correctors=config.n_correctors,
            ddt_corr=config.ddt_corr,
            consistent=config.consistent,
            floor_consistent=True,
        )


@dataclass(frozen=True)
class _PredictedFlux:
    """Momentum prediction without the pressure gradient.

    Attributes
    ----------
    hby_a : Tensor
        ``HbyA`` per cell, SIMPLEC-adjusted when enabled.
    phi_hby_a : FaceField
        Its flux with ``ddtCorr``, ``adjustPhi`` and buoyancy applied.
    r_at_u : CellField
        Pressure diffusivity, ``rAU`` or SIMPLEC ``rAtU``.
    body_force : Tensor or None
        Reconstructed buoyancy, added back to the corrected velocity.
    """

    hby_a: Float[Tensor, "C 3"]
    phi_hby_a: FaceField
    r_at_u: CellField
    body_force: Float[Tensor, "C 3"] | None


class PressureCorrector(IPressureCorrector):
    """``nCorrectors`` pressure equations on one frozen momentum matrix.

    Each corrector follows OpenFOAM ``pEqn.H``: predict ``phiHbyA``,
    solve ``laplacian(rAtU, p) = div(phiHbyA)`` with its non-orthogonal
    correctors, then correct ``phi`` and ``U``. With ``relax_pressure``
    the incoming pressure is stored as the previous iterate, so
    relaxation blends toward the pressure of the previous outer
    iteration.

    Parameters
    ----------
    context : SolverContext
        Discretisation, pressure solver, relaxation, term weights and the
        momentum history used by ``ddtCorr``.
    algorithm : SIMPLEAlgorithm or PISOAlgorithm or PIMPLEAlgorithm
        Non-orthogonal correctors and the pressure reference.
    options : PressureOptions
        Algorithm-specific pressure settings.
    heat : BoussinesqConfig, optional
        Buoyancy settings for the flux correction.
    """

    def __init__(
        self,
        context: SolverContext,
        algorithm: SIMPLEAlgorithm | PISOAlgorithm | PIMPLEAlgorithm,
        options: PressureOptions,
        *,
        heat: BoussinesqConfig | None = None,
    ) -> None:
        self.context = context
        self.algorithm = algorithm
        self.options = options
        self.heat = heat

    @override
    def correct(
        self,
        state: CouplingState,
        matrix: FvMatrix,
        time: StepTime,
        *,
        final: bool,
        grad_mode: SolverGradMode,
    ) -> FlowStep:
        options = self.options
        final = final or options.always_final
        velocity, pressure, phi = state.velocity, state.pressure, state.phi
        if options.relax_pressure:
            factor = find_relaxation_factor(
                self.context.solution.relaxation_factors.fields,
                pressure.name or PRESSURE,
                final=final,
            )
            if factor is not None and factor != 1.0:
                pressure = pressure.store_prev_iter()
        temperature = state.fields.get(TEMPERATURE)
        records: list[SolveRecord] = []
        # U and phi change on each pass. The momentum matrix stays frozen.
        for corrector in range(options.n_correctors):
            predicted = self._predict_flux(
                velocity, pressure, phi, matrix, temperature, time
            )
            pressure, phi, solves = self._solve_pressure(
                velocity,
                pressure,
                phi,
                matrix,
                predicted,
                final=final,
                final_inner=corrector + 1 == options.n_correctors,
                grad_mode=grad_mode,
            )
            velocity = self._correct_velocity(
                velocity, pressure, phi, predicted
            )
            records.extend(solves)
        return FlowStep(velocity, pressure, phi, records)

    def _predict_flux(
        self,
        velocity: CellField,
        pressure: CellField,
        phi: FaceField,
        matrix: FvMatrix,
        temperature: CellField | None,
        time: StepTime,
    ) -> _PredictedFlux:
        """``rAU``, ``HbyA`` and ``phiHbyA`` with every flux correction.

        Order follows OpenFOAM: ``constrainHbyA``, ``ddtCorr``,
        ``adjustPhi``, SIMPLEC, then the buoyancy flux.
        """
        context, options = self.context, self.options
        r_au = _reciprocal_field(pressure, 1.0 / matrix.A(), RAU)
        hby_a = constrain_hby_a(
            broadcast_to(r_au.data, velocity.data) * matrix.H(velocity.data),
            velocity,
        )
        phi_hby_a = flux(hby_a).with_name(PHI_HBY_A)
        if options.ddt_corr:
            if time.dt is None:
                raise ValueError("ddtCorr requires the time step")
            phi_hby_a = _add_ddt_corr(
                phi_hby_a,
                velocity,
                phi,
                r_au,
                context.scheme,
                time.dt,
                r_delta_t=time.r_delta_t,
                memory=context.memory(EquationName.MOMENTUM),
            )
        if context.solution.adjust_phi:
            phi_hby_a, _closed = adjust_phi(phi_hby_a, velocity, pressure)
        # SIMPLEC replaces rAU with rAtU and adjusts phiHbyA and HbyA.
        hby_data, r_at_u = hby_a.data, r_au
        if options.consistent:
            r_at_u, phi_hby_a, hby_data = _simplec(
                matrix,
                r_au,
                pressure,
                phi_hby_a,
                hby_data,
                context.scheme,
                floor=options.floor_consistent,
            )
        body_force = None
        body = _buoyancy_flux(
            phi_hby_a,
            r_at_u,
            temperature,
            self.heat,
            context.scheme,
            context.operators,
        )
        if body is not None:
            phi_hby_a, body_force = body
        return _PredictedFlux(hby_data, phi_hby_a, r_at_u, body_force)

    def _solve_pressure(
        self,
        velocity: CellField,
        pressure: CellField,
        phi: FaceField,
        matrix: FvMatrix,
        predicted: _PredictedFlux,
        *,
        final: bool,
        final_inner: bool,
        grad_mode: SolverGradMode,
    ) -> tuple[CellField, FaceField, list[SolveRecord]]:
        """Solve ``laplacian(rAtU, p) = div(phiHbyA)`` and correct ``phi``.

        The final pressure solver is used only on the last inner and
        non-orthogonal pass of a final outer iteration. ``phi`` takes the
        unrelaxed pressure; the returned pressure is relaxed afterwards.
        """
        context = self.context
        phi_hby_a, r_at_u = predicted.phi_hby_a, predicted.r_at_u
        name = pressure.name or PRESSURE
        # Right-hand side of the pressure Poisson, fixed across the loop.
        predicted_divergence = gauss_div(pressure.grid, phi_hby_a)
        reference = _reference(self.algorithm, pressure)
        records: list[SolveRecord] = []
        last = self.algorithm.n_non_orthogonal_correctors
        for correction in range(last + 1):
            pressure = constrain_pressure(pressure, velocity, phi_hby_a, r_at_u)
            pressure_matrix = context.scheme.fvm.laplacian(
                r_at_u, pressure
            ).add_source(pressure.grid.cell_volumes * predicted_divergence)
            boundary = require_boundary(pressure)
            solve_matrix = pressure_matrix.with_fixed_values(
                boundary.fixed_cells, boundary.fixed_values
            )
            if reference is not None:
                solve_matrix = solve_matrix.with_reference(*reference)
            solver = context.solution.solver(
                name, final=final and final_inner and correction == last
            )
            label = f"{name}, corrector {correction + 1}" if last else name
            logger.info("Solving for %s", label)
            pressure_values, performance = solve(
                solve_matrix, solver, pressure.data, grad_mode=grad_mode
            )
            performance.log(label)
            records.append(SolveRecord(name, performance))
            if correction == last:
                phi = _corrected_flux(
                    phi,
                    phi_hby_a,
                    pressure,
                    r_at_u,
                    pressure_matrix,
                    pressure_values,
                )
            pressure = pressure.with_data(pressure_values)
        pressure = constrain_pressure(pressure, velocity, phi_hby_a, r_at_u)
        if self.options.relax_pressure:
            pressure = _relax_pressure(
                pressure, context.solution.relaxation_factors, final
            )
        return apply_fixed_cells(pressure), phi, records

    def _correct_velocity(
        self,
        velocity: CellField,
        pressure: CellField,
        phi: FaceField,
        predicted: _PredictedFlux,
    ) -> CellField:
        """``U = HbyA - rAtU grad(p) + rAtU buoyancy``, patches corrected."""
        r_at_u = predicted.r_at_u.data
        gradient = self.context.scheme.fvc.grad(pressure)
        updated = predicted.hby_a - broadcast_to(r_at_u, gradient) * gradient
        if predicted.body_force is not None:
            body_force = predicted.body_force
            updated = updated + broadcast_to(r_at_u, body_force) * body_force
        return apply_fixed_cells(
            correct_inlet_outlet(velocity.with_data(updated), phi)
        )


def _corrected_flux(
    phi: FaceField,
    phi_hby_a: FaceField,
    pressure: CellField,
    r_at_u: CellField,
    pressure_matrix: FvMatrix,
    pressure_values: Float[Tensor, " C"],
) -> FaceField:
    """``phi = phiHbyA - flux(p)``, keeping the time history of ``phi``.

    ``pressure`` carries the boundary conditions; ``pressure_values`` is
    the unrelaxed solution of ``pressure_matrix``.
    """
    boundary_pressure_flux = boundary_flux(pressure, r_at_u, pressure_values)
    assert_compatible(
        phi_hby_a.dimension,
        boundary_pressure_flux.dimension,
        "pressure flux correction",
    )
    pressure_flux = boundary_pressure_flux.with_single(
        pressure_matrix.flux(pressure_values)
    )
    return (
        (phi_hby_a - pressure_flux)
        .with_name(phi.name or PHI)
        .with_time_history(phi)
    )


def _simplec(
    momentum_matrix: FvMatrix,
    r_au: CellField,
    pressure: CellField,
    phi_hby_a: FaceField,
    hby_data: Float[Tensor, "C 3"],
    scheme: IDiscretization,
    *,
    floor: bool,
) -> tuple[CellField, FaceField, Float[Tensor, "C 3"]]:
    """SIMPLEC ``rAtU`` and the flux and ``HbyA`` corrections."""
    # rAtU = 1 / (A - H1). H1 is the off-diagonal sum, so this removes
    # the neighbour contribution that SIMPLE leaves inside rAU.
    reciprocal = 1.0 / r_au.data - momentum_matrix.H1()
    # PIMPLE refuses a coefficient below 0.1 A, which would amplify U.
    if floor:
        reciprocal = torch.maximum(reciprocal, 0.1 / r_au.data)
    r_at_u = _reciprocal_field(pressure, 1.0 / reciprocal, RATU)
    difference = interpolate(r_at_u - r_au)
    correction = difference * (
        scheme.fvc.sn_grad(pressure) * FaceField.mag_Sf(pressure.grid)
    )
    gradient = scheme.fvc.grad(pressure)
    delta = broadcast_to(r_au.data - r_at_u.data, gradient) * gradient
    return r_at_u, phi_hby_a + correction, hby_data - delta


def _add_ddt_corr(
    phi_hby_a: FaceField,
    velocity: CellField,
    phi: FaceField,
    r_au: CellField,
    scheme: IDiscretization,
    dt: float,
    *,
    r_delta_t: Float[Tensor, " C"] | CellField | None,
    memory: CrankNicolsonMemory | None,
) -> FaceField:
    """``phiHbyA += interpolate(rAU) * ddtCorr(U, phi)``."""
    selected = scheme.ddt_scheme(velocity.name or VELOCITY)
    corr = scheme.operators.ddt(selected).correct_flux(
        velocity,
        phi,
        dt,
        r_delta_t=r_delta_t,
        memory=memory,
    )
    face = interpolate(r_au)
    weighted = face * corr
    return phi_hby_a + weighted


def _buoyancy_flux(
    phi_hby_a: FaceField,
    r_at_u: CellField,
    temperature: CellField | None,
    heat: BoussinesqConfig | None,
    scheme: IDiscretization,
    operators: OperatorWeights | None,
) -> tuple[FaceField, Float[Tensor, "C 3"]] | None:
    """``phiHbyA += phig`` and the reconstructed buoyancy force."""
    if heat is None or temperature is None:
        return None
    hydrostatic = hydrostatic_flux(temperature, heat, scheme)
    weight = (
        None
        if operators is None
        else operators.get((EquationName.MOMENTUM, buoyancy_name()))
    )
    if weight is not None:
        hydrostatic = hydrostatic.map(lambda block: block * weight)
    face = scheme.fvc.interpolate(r_at_u)
    added = pressure_flux(face, hydrostatic)
    return phi_hby_a + added, reconstruct(hydrostatic)


def _reciprocal_field(
    template: CellField, values: Float[Tensor, " C"], name: FieldName
) -> CellField:
    """Scalar field with zero-gradient patches, named for ``fvSchemes``.

    The field is a reciprocal matrix coefficient (``rAU``, ``rAtU``), so
    its dimension is time for an incompressible momentum equation.  The
    dimension of ``template`` is not reused because the template is the
    pressure.
    """
    patches = {patch: ZeroGradientBC() for patch in template.grid.patches}
    field = CellField.zeros(
        template.grid, dimTime, boundary_conditions=patches, name=name
    )
    return correct_boundary(field.with_data(values))


def _reference(
    algorithm: SIMPLEAlgorithm | PISOAlgorithm | PIMPLEAlgorithm,
    pressure: CellField,
) -> tuple[int, float] | None:
    """``(pRefCell, pRefValue)`` when the pressure equation needs a pin."""
    if not needs_reference(pressure):
        return None
    cell, value = algorithm.p_ref_cell, algorithm.p_ref_value
    if cell is None and value is None:
        raise ValueError(
            "pressure has no fixed value; set pRefCell and pRefValue"
        )
    if cell is None or value is None:
        raise ValueError("pRefCell and pRefValue are set together")
    if not 0 <= cell < pressure.grid.num_cells:
        raise ValueError(f"pressure reference cell {cell} is outside the grid")
    return cell, value


def _relax_pressure(
    pressure: CellField, factors: RelaxationFactorsConfig, final: bool
) -> CellField:
    factor = find_relaxation_factor(
        factors.fields, pressure.name or PRESSURE, final=final
    )
    if factor is None:
        return pressure
    return pressure.relax(factor)
