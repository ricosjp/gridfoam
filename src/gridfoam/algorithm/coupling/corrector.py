"""Corrector stage: HbyA, pressure Poisson, velocity update.

Runs ``nCorrectors`` times on one frozen momentum matrix.  OpenFOAM
boundary constraints such as ``constrainHbyA`` come from
:mod:`gridfoam.algorithm.support`. :class:`PressureCorrector` implements
the pressure stage of :mod:`gridfoam.algorithm.coupling.interfaces`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace
from typing import override

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.algorithm.coupling.interfaces import IPressureCorrector
from gridfoam.algorithm.result import FlowStep, SolveRecord
from gridfoam.algorithm.state import CouplingState, StepTime
from gridfoam.algorithm.support.hby_a import constrain_hby_a
from gridfoam.algorithm.support.phi import adjust_phi, needs_reference
from gridfoam.algorithm.support.pressure import constrain_pressure
from gridfoam.boundary.conditions.basic import ZeroGradientBC
from gridfoam.boundary.correct import apply_fixed_cells, correct_boundary
from gridfoam.boundary.flow import correct_inlet_outlet
from gridfoam.core.fields import CellField, FaceField, require_boundary
from gridfoam.equation.helper import find_relaxation_factor
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.interpolate import interpolate
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.fv.operators.div import gauss_div
from gridfoam.fv.operators.flux import flux
from gridfoam.fv.operators.laplacian import boundary_flux
from gridfoam.fv.operators.reconstruct import reconstruct
from gridfoam.linalg.interfaces import ISolverProvider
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
from gridfoam.meta.term_names import TermName, buoyancy_name
from gridfoam.physics.heat.boussinesq import (
    hydrostatic_flux,
    pressure_flux,
)
from gridfoam.utils.broadcast import broadcast_to
from gridfoam.utils.dimensions import assert_compatible, dimTime

logger = logging.getLogger(__name__)


def pressure_loop(
    velocity: CellField,
    pressure: CellField,
    phi: FaceField,
    momentum_matrix: FvMatrix,
    scheme: IDiscretization,
    solution: ISolverProvider,
    algorithm: SIMPLEAlgorithm | PISOAlgorithm | PIMPLEAlgorithm,
    *,
    n_correctors: int,
    relax_pressure: bool,
    ddt_corr: bool,
    consistent: bool,
    floor_consistent: bool,
    dt: float | None,
    r_delta_t: Float[Tensor, " C"] | CellField | None = None,
    memory: CrankNicolsonMemory | None = None,
    final: bool = False,
    temperature: CellField | None = None,
    heat: BoussinesqConfig | None = None,
    operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
    grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
) -> FlowStep:
    """``nCorrectors`` pressure equations on one frozen momentum matrix.

    Parameters
    ----------
    velocity : CellField
        Velocity updated on each pressure corrector.
    pressure : CellField
        Pressure updated on each pressure corrector.
    phi : FaceField
        Volumetric flux updated on each pressure corrector.
    momentum_matrix : FvMatrix
        Frozen momentum operator shared by every corrector.
    scheme : IDiscretization
        ``fvSchemes`` lookup for gradients, fluxes and time schemes.
    solution : ISolverProvider
        Pressure solver and field relaxation selected by field name.
    algorithm : SIMPLEAlgorithm or PISOAlgorithm or PIMPLEAlgorithm
        Non-orthogonal correctors and the pressure reference.
    n_correctors : int
        Number of pressure equations to run.
    relax_pressure : bool
        Relax the pressure field after each non-orthogonal loop.
    ddt_corr : bool
        Add ``ddtCorr`` to the predicted flux before the pressure solve.
    consistent : bool
        Use the SIMPLEC ``rAtU`` adjustment.
    floor_consistent : bool
        Keep the SIMPLEC coefficient at least ``0.1 A``.
    dt : float or None
        Time-step width required when ``ddt_corr`` is true.
    r_delta_t : Tensor or CellField, optional
        Cell-wise inverse time steps passed to ``ddtCorr``.
    memory : CrankNicolsonMemory, optional
        Crank-Nicolson history used by ``ddtCorr``.
    final : bool, optional
        Select final relaxation and the final pressure solver.
    temperature : CellField, optional
        Temperature used for the Boussinesq flux correction.
    heat : BoussinesqConfig, optional
        Buoyancy settings, or no flux correction when omitted.
    operators : mapping of (equation name, term) to Tensor, optional
        Buoyancy weight for the momentum equation, left unscaled when
        omitted.
    grad_mode : SolverGradMode, optional
        ``adjoint`` uses one transposed solve; ``unrolled`` records the
        Krylov iteration.

    Returns
    -------
    FlowStep
        Velocity, pressure, flux and the pressure solves of every pass.

    Raises
    ------
    ValueError
        ``ddt_corr`` is set without ``dt``, or a required pressure
        reference is missing, partial, or off the grid.
    """
    records: list[SolveRecord] = []
    # U and phi change on each pass. The momentum matrix stays frozen.
    for corrector in range(n_correctors):
        corrected = correct_pressure_velocity(
            velocity,
            pressure,
            phi,
            momentum_matrix,
            scheme,
            solution,
            algorithm,
            relax_pressure=relax_pressure,
            ddt_corr=ddt_corr,
            consistent=consistent,
            floor_consistent=floor_consistent,
            dt=dt,
            r_delta_t=r_delta_t,
            memory=memory,
            final=final,
            final_inner=corrector + 1 == n_correctors,
            temperature=temperature,
            heat=heat,
            operators=operators,
            grad_mode=grad_mode,
        )
        velocity = corrected.velocity
        pressure = corrected.pressure
        phi = corrected.phi
        records.extend(corrected.performances)
    return FlowStep(velocity, pressure, phi, records)


class PressureCorrector(IPressureCorrector):
    """``nCorrectors`` pressure equations with fixed algorithm options.

    With ``relax_pressure``, the incoming pressure is stored as the
    previous iterate before the loop, so relaxation blends toward the
    pressure of the previous outer iteration.

    Parameters
    ----------
    scheme : IDiscretization
        ``fvSchemes`` lookup.
    solution : ISolverProvider
        Pressure solver and field relaxation.
    algorithm : SIMPLEAlgorithm or PISOAlgorithm or PIMPLEAlgorithm
        Non-orthogonal correctors and the pressure reference.
    n_correctors : int
        Number of pressure equations per iteration.
    relax_pressure : bool
        Relax pressure after each non-orthogonal loop.
    ddt_corr : bool
        Add ``ddtCorr`` to the predicted flux.
    consistent : bool
        Use the SIMPLEC ``rAtU``.
    floor_consistent : bool
        Keep the SIMPLEC coefficient at least ``0.1 A``.
    always_final : bool, optional
        Use ``Final`` solvers regardless of the iteration (PISO).
    heat : BoussinesqConfig, optional
        Buoyancy settings for the flux correction.
    operators : mapping, optional
        Weights keyed by ``(equation name, term name)``.
    memory : CrankNicolsonMemory, optional
        Crank-Nicolson history of momentum used by ``ddtCorr``.
    """

    def __init__(
        self,
        scheme: IDiscretization,
        solution: ISolverProvider,
        algorithm: SIMPLEAlgorithm | PISOAlgorithm | PIMPLEAlgorithm,
        *,
        n_correctors: int,
        relax_pressure: bool,
        ddt_corr: bool,
        consistent: bool,
        floor_consistent: bool,
        always_final: bool = False,
        heat: BoussinesqConfig | None = None,
        operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
        memory: CrankNicolsonMemory | None = None,
    ) -> None:
        self.scheme = scheme
        self.solution = solution
        self.algorithm = algorithm
        self.n_correctors = n_correctors
        self.relax_pressure = relax_pressure
        self.ddt_corr = ddt_corr
        self.consistent = consistent
        self.floor_consistent = floor_consistent
        self.always_final = always_final
        self.heat = heat
        self.operators = {} if operators is None else operators
        self.memory = memory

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
        final = final or self.always_final
        pressure = state.pressure
        if self.relax_pressure:
            factor = find_relaxation_factor(
                self.solution.relaxation_factors.fields,
                pressure.name or PRESSURE,
                final=final,
            )
            if factor is not None and factor != 1.0:
                pressure = pressure.store_prev_iter()
        return pressure_loop(
            state.velocity,
            pressure,
            state.phi,
            matrix,
            self.scheme,
            self.solution,
            self.algorithm,
            n_correctors=self.n_correctors,
            relax_pressure=self.relax_pressure,
            ddt_corr=self.ddt_corr,
            consistent=self.consistent,
            floor_consistent=self.floor_consistent,
            dt=time.dt,
            r_delta_t=time.r_delta_t,
            memory=self.memory,
            final=final,
            temperature=state.fields.get(TEMPERATURE),
            heat=self.heat,
            operators=self.operators,
            grad_mode=grad_mode,
        )


def correct_pressure_velocity(
    velocity: CellField,
    pressure: CellField,
    phi: FaceField,
    momentum_matrix: FvMatrix,
    scheme: IDiscretization,
    solution: ISolverProvider,
    algorithm: SIMPLEAlgorithm | PISOAlgorithm | PIMPLEAlgorithm,
    *,
    relax_pressure: bool,
    ddt_corr: bool,
    consistent: bool,
    floor_consistent: bool,
    dt: float | None,
    r_delta_t: Float[Tensor, " C"] | CellField | None = None,
    memory: CrankNicolsonMemory | None = None,
    final: bool = False,
    final_inner: bool = True,
    temperature: CellField | None = None,
    heat: BoussinesqConfig | None = None,
    operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
    grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
) -> FlowStep:
    """One pressure–velocity correction, in equation order.

    ``rAU = 1/A``; ``HbyA = rAU H(U)``; ``phiHbyA = flux(HbyA)``;
    ``laplacian(rAtU, p) = div(phiHbyA)``;
    ``phi = phiHbyA - flux(p)``; ``U = HbyA - rAtU grad(p)``.

    SIMPLE uses ``rAtU = rAU``; SIMPLEC adjusts it and ``HbyA`` before
    the pressure equation. Time and buoyancy corrections enter the
    predicted flux before pressure boundary constraints. Flux correction
    precedes pressure relaxation; velocity correction follows it.
    Buoyancy weights use the fixed ``MOMENTUM`` name, as in prediction.
    ``final`` selects outer-iteration relaxation. The final pressure solver
    is used only when it is also the last inner and non-orthogonal pass.

    Parameters
    ----------
    velocity : CellField
        Velocity corrected after the pressure equation.
    pressure : CellField
        Pressure solved and then optionally relaxed.
    phi : FaceField
        Incoming flux whose time history is kept on the corrected flux.
    momentum_matrix : FvMatrix
        Momentum operator supplying ``A`` and ``H(U)``.
    scheme : IDiscretization
        ``fvSchemes`` lookup for gradients, interpolation and ``ddt``.
    solution : ISolverProvider
        Pressure solver and field relaxation selected by field name.
    algorithm : SIMPLEAlgorithm or PISOAlgorithm or PIMPLEAlgorithm
        Non-orthogonal correctors and the pressure reference.
    relax_pressure : bool
        Relax pressure after the non-orthogonal loop.
    ddt_corr : bool
        Add ``ddtCorr`` to the predicted flux before the pressure solve.
    consistent : bool
        Replace ``rAU`` with the SIMPLEC ``rAtU`` before the pressure
        equation.
    floor_consistent : bool
        Keep the SIMPLEC coefficient at least ``0.1 A``.
    dt : float or None
        Time-step width required when ``ddt_corr`` is true.
    r_delta_t : Tensor or CellField, optional
        Cell-wise inverse time steps passed to ``ddtCorr``.
    memory : CrankNicolsonMemory, optional
        Crank-Nicolson history used by ``ddtCorr``.
    final : bool, optional
        Select outer-iteration relaxation and the final pressure solver.
    final_inner : bool, optional
        Last pressure corrector, which the final solver also requires.
    temperature : CellField, optional
        Temperature used for the Boussinesq flux correction.
    heat : BoussinesqConfig, optional
        Buoyancy settings, or no flux correction when omitted.
    operators : mapping of (equation name, term) to Tensor, optional
        Buoyancy weight for the momentum equation, left unscaled when
        omitted.
    grad_mode : SolverGradMode, optional
        ``adjoint`` uses one transposed solve; ``unrolled`` records the
        Krylov iteration.

    Returns
    -------
    FlowStep
        Corrected velocity, pressure and flux, plus the pressure solves.

    Raises
    ------
    ValueError
        ``ddt_corr`` is set without ``dt``, or a required pressure
        reference is missing, partial, or off the grid.
    """
    # Pressure equation assembly: rAU = 1/A, HbyA = rAU*H(U), phiHbyA.
    r_au = _reciprocal_field(pressure, 1.0 / momentum_matrix.A(), RAU)
    hby_a = constrain_hby_a(
        broadcast_to(r_au.data, velocity.data)
        * momentum_matrix.H(velocity.data),
        velocity,
    )
    phi_hby_a = flux(hby_a).with_name(PHI_HBY_A)
    if ddt_corr:
        if dt is None:
            raise ValueError("ddtCorr requires the time step")
        phi_hby_a = _add_ddt_corr(
            phi_hby_a,
            velocity,
            phi,
            r_au,
            scheme,
            dt,
            r_delta_t=r_delta_t,
            memory=memory,
        )
    if solution.adjust_phi:
        phi_hby_a, _closed = adjust_phi(phi_hby_a, velocity, pressure)
    # SIMPLEC replaces rAU with rAtU and adjusts phiHbyA and HbyA.
    hby_data = hby_a.data
    r_at = r_au
    if consistent:
        r_at, phi_hby_a, hby_data = _simplec(
            momentum_matrix,
            r_au,
            pressure,
            phi_hby_a,
            hby_data,
            scheme,
            floor=floor_consistent,
        )
    body = _buoyancy_flux(
        phi_hby_a,
        r_at,
        temperature,
        heat,
        scheme,
        operators,
    )
    if body is not None:
        phi_hby_a, body_force = body
    else:
        body_force = None
    # Pressure Poisson: laplacian(rAtU, p) = div(phiHbyA).
    name = pressure.name or PRESSURE
    fvm = scheme.fvm
    # Right-hand side of the pressure Poisson, fixed across the loop.
    predicted_divergence = gauss_div(pressure.grid, phi_hby_a)
    reference = _reference(algorithm, pressure)
    records: list[SolveRecord] = []
    last = algorithm.n_non_orthogonal_correctors
    for correction in range(last + 1):
        pressure = constrain_pressure(pressure, velocity, phi_hby_a, r_at)
        pressure_matrix = fvm.laplacian(r_at, pressure).add_source(
            pressure.grid.cell_volumes * predicted_divergence
        )
        boundary = require_boundary(pressure)
        solve_matrix = pressure_matrix.with_fixed_values(
            boundary.fixed_cells, boundary.fixed_values
        )
        if reference is not None:
            solve_matrix = solve_matrix.with_reference(*reference)
        solver = solution.solver(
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
            # phi = phiHbyA - flux(p). Use the unrelaxed pressure and
            # retain the incoming flux's time history for transient runs.
            boundary_pressure_flux = boundary_flux(
                pressure, r_at, pressure_values
            )
            assert_compatible(
                phi_hby_a.dimension,
                boundary_pressure_flux.dimension,
                "pressure flux correction",
            )
            phi = replace(
                phi_hby_a.with_name(phi.name or PHI),
                single=phi_hby_a.single - pressure_matrix.flux(pressure_values),
                domain=phi_hby_a.domain - boundary_pressure_flux.domain,
                immersed_owner=(
                    phi_hby_a.immersed_owner
                    - boundary_pressure_flux.immersed_owner
                ),
                immersed_neighbour=(
                    phi_hby_a.immersed_neighbour
                    - boundary_pressure_flux.immersed_neighbour
                ),
                old_time=phi.old_time,
                delta_t0=phi.delta_t0,
            )
        pressure = pressure.with_data(pressure_values)
    pressure = constrain_pressure(pressure, velocity, phi_hby_a, r_at)
    if relax_pressure:
        pressure = _relax_pressure(pressure, solution.relaxation_factors, final)
    pressure = apply_fixed_cells(pressure)
    # Velocity correction: U = HbyA - rAtU grad(p) + rAtU*buoyancy.
    gradient = scheme.fvc.grad(pressure)
    updated = hby_data - broadcast_to(r_at.data, gradient) * gradient
    if body_force is not None:
        updated = updated + broadcast_to(r_at.data, body_force) * body_force
    velocity = apply_fixed_cells(
        correct_inlet_outlet(velocity.with_data(updated), phi)
    )
    return FlowStep(velocity, pressure, phi, records)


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
    r_at = _reciprocal_field(pressure, 1.0 / reciprocal, RATU)
    difference = interpolate(r_at - r_au)
    correction = difference * (
        scheme.fvc.sn_grad(pressure) * FaceField.mag_Sf(pressure.grid)
    )
    gradient = scheme.fvc.grad(pressure)
    delta = broadcast_to(r_au.data - r_at.data, gradient) * gradient
    return r_at, phi_hby_a + correction, hby_data - delta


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
    r_at: CellField,
    temperature: CellField | None,
    heat: BoussinesqConfig | None,
    scheme: IDiscretization,
    operators: Mapping[tuple[EquationName, TermName], Tensor] | None,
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
    face = scheme.fvc.interpolate(r_at)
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
