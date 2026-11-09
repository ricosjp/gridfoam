"""potentialFoam: velocity potential and optional Euler pressure.

Uses :mod:`gridfoam.algorithm.support` for the shared Poisson loop,
``adjustPhi``, ``fvc::flux`` and ``fvc::reconstruct`` — the same
utilities as the pressure–velocity corrector.  This module only adds
potentialFoam boundary inference and the optional pressure reconstruction.
There is no time loop and no rotating frame.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.algorithm.support.phi import adjust_phi, needs_reference
from gridfoam.algorithm.support.poisson import PoissonSolution, solve_poisson
from gridfoam.boundary.conditions.basic import DirichletBC, ZeroGradientBC
from gridfoam.boundary.conditions.flow import (
    FixedFluxPressureBC,
    InletOutletBC,
    PressureInletOutletVelocityBC,
    TotalPressureBC,
)
from gridfoam.boundary.conditions.types import (
    BoundaryCondition,
)
from gridfoam.boundary.correct import (
    apply_fixed_cells,
    correct_boundary,
    evaluate_local_boundaries,
)
from gridfoam.boundary.flow import correct_inlet_outlet
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.interface import IGrid
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.div import gauss_div
from gridfoam.fv.operators.flux import flux
from gridfoam.fv.operators.reconstruct import reconstruct
from gridfoam.linalg.interfaces import ILinearSolver
from gridfoam.linalg.performance import SolverPerformance
from gridfoam.meta.config import PotentialFlowConfig, SolverConfig
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import BoundaryKind, FaceSide
from gridfoam.meta.field_names import (
    PRESSURE,
    VELOCITY,
    VELOCITY_POTENTIAL,
    div_field_name,
)
from gridfoam.utils.dimensions import (
    dimAcceleration,
    dimKinematicPressure,
    dimVelocityPotential,
)
from gridfoam.utils.safe import small_like


@dataclass(frozen=True)
class PotentialFlow:
    """Result of one potentialFoam solve.

    Attributes
    ----------
    velocity : CellField
        Reconstructed velocity with corrected boundaries.
    phi : FaceField
        Volumetric flux after ``phi -= flux(Phi)`` on every face block.
    potential : CellField
        Velocity potential ``Phi``.
    pressure : CellField
        Kinematic pressure.  Solved from the streamline Euler equation
        when ``write_pressure`` was set.  Otherwise the internal field is
        whatever was passed in, or zero when the conditions were inferred,
        and the patch types are the ones ``adjustPhi`` inspected.
    continuity_error : Tensor
        Volume-weighted average of ``|div(phi)|``.
    velocity_error : Tensor
        ``sqrt(sum(sqr(flux(U) - phi))) / sum(magSf)``.  Each geometric
        face is counted once; an immersed face uses its owner side.
    performances : tuple of SolverPerformance
        Potential iterations, then the Euler pressure iterations.
    """

    velocity: CellField
    phi: FaceField
    potential: CellField
    pressure: CellField
    continuity_error: Float[Tensor, ""]
    velocity_error: Float[Tensor, ""]
    performances: tuple[SolverPerformance, ...]


class PotentialFlowSolver:
    """Potential-flow initialisation with explicit solver dependencies."""

    def __init__(
        self,
        scheme: IDiscretization,
        solver: SolverConfig | ILinearSolver,
        config: PotentialFlowConfig,
        *,
        pressure_solver: SolverConfig | ILinearSolver | None = None,
    ) -> None:
        self.scheme = scheme
        self.solver = solver
        self.config = config
        self.pressure_solver = pressure_solver

    def initialize(
        self,
        velocity: CellField,
        *,
        pressure: CellField | None = None,
        potential: CellField | None = None,
        initialise_boundary: bool = False,
        write_pressure: bool = False,
    ) -> PotentialFlow:
        """Solve potential, reconstruct velocity, optionally solve pressure.

        Parameters
        ----------
        velocity : CellField
            Velocity of shape ``(3,)``, with its internal field set to
            zero and its patch conditions kept.
        pressure : CellField, optional
            Case pressure, or patch types inferred from the velocity.
        potential : CellField, optional
            Velocity potential, or patch types inferred from the pressure.
        initialise_boundary : bool, optional
            Re-evaluate velocity boundaries after the internal field is
            zeroed.
        write_pressure : bool, optional
            Solve the streamline Euler pressure.

        Returns
        -------
        PotentialFlow
            Velocity, flux, potential, pressure and the OpenFOAM error
            reports.

        Raises
        ------
        ValueError
            ``velocity`` does not have component shape ``(3,)``.
        """
        scheme, solver, config = self.scheme, self.solver, self.config
        pressure_solver = self.pressure_solver
        if velocity.component_shape != (3,):
            raise ValueError(
                "potential flow expects a velocity of component shape (3,), "
                + f"got {velocity.component_shape}"
            )
        # Drop the internal velocity. Boundary values stay unless asked.
        flow = _zero_internal(velocity, initialise_boundary)
        # Face flux of that boundary velocity, before the potential solve.
        phi = flux(flow)
        # Case pressure, or patch types inferred by inverting those of U.
        pressure_field = (
            pressure if pressure is not None else _pressure_field(flow)
        )
        if not pressure_field.name:
            pressure_field = pressure_field.with_name(PRESSURE)
        # Scale adjustable outflow so the potential Poisson can balance.
        phi, _closed = adjust_phi(phi, flow, pressure_field)
        # Case potential, or patch types inferred by inverting those of p.
        phi_field = (
            potential
            if potential is not None
            else _potential_field(pressure_field)
        )
        if not phi_field.name:
            phi_field = phi_field.with_name(VELOCITY_POTENTIAL)
        # laplacian(Phi) = div(phi). The last pass does phi -= flux(Phi).
        solved = solve_poisson(
            phi_field,
            scheme,
            solver,
            n_non_orthogonal=config.n_non_orthogonal_correctors,
            rhs=gauss_div(flow.grid, phi),
            reference=_reference(
                phi_field,
                config.phi_ref_cell,
                config.phi_ref_value,
                "Phi",
            ),
            phi=phi,
        )
        if solved.phi is None:
            raise RuntimeError("the potential equation did not return a flux")
        phi = solved.phi
        # Cell velocity from the corrected face flux.
        reconstructed = flow.with_data(reconstruct(phi))
        # inletOutlet reads the corrected flux, as potentialFoam does.
        flow = apply_fixed_cells(correct_inlet_outlet(reconstructed, phi))
        # Optional streamline Euler pressure on the irrotational field.
        if write_pressure:
            pressure_field, pressure_run = _euler_pressure(
                flow,
                phi,
                pressure_field,
                scheme,
                solver if pressure_solver is None else pressure_solver,
                config,
            )
            performances = solved.performances + pressure_run.performances
        else:
            performances = solved.performances
        return PotentialFlow(
            flow,
            phi,
            solved.field,
            pressure_field,
            _continuity(phi),
            _velocity_error(flow, phi),
            performances,
        )


def potential_flow(
    velocity: CellField,
    scheme: IDiscretization,
    solver: SolverConfig | ILinearSolver,
    config: PotentialFlowConfig,
    *,
    pressure: CellField | None = None,
    potential: CellField | None = None,
    initialise_boundary: bool = False,
    write_pressure: bool = False,
    pressure_solver: SolverConfig | ILinearSolver | None = None,
) -> PotentialFlow:
    """Initialise an irrotational velocity field from a potential solve.

    Solves for a velocity potential, reconstructs a divergence-free
    flux, and optionally a Bernoulli pressure (OpenFOAM
    ``potentialFoam`` on a stationary grid).

    Parameters
    ----------
    velocity : CellField
        Velocity, component shape ``(3,)``.  The internal field is set to
        zero and the patch conditions are kept.  Without
        ``initialise_boundary`` the evaluated boundary values are kept as
        well, which is how an outlet ``zeroGradient`` still carries the
        velocity stored on the patch.
    scheme : IDiscretization
        ``fvSchemes``.  ``laplacian(Phi)`` and, when writing pressure,
        ``div(phi, U)`` and ``div(div(phi, U))`` are read from it.
    solver : SolverConfig or ILinearSolver
        Linear solver for ``Phi``.
    config : PotentialFlowConfig
        Non-orthogonal iterations and the reference cells.
    pressure : CellField, optional
        Pressure read from the case.  When omitted, patch types are
        inferred from the velocity: a patch that fixes ``U`` gets
        ``zeroGradient``, and every other patch gets ``fixedValue`` zero.
    potential : CellField, optional
        Velocity potential read from the case.  When omitted, a patch
        that fixes ``p`` gets ``fixedValue`` zero and every other patch
        gets ``zeroGradient``.
    initialise_boundary : bool, optional
        OpenFOAM ``-initialiseUBCs``.  Re-evaluate the velocity boundary
        after the internal field is zeroed, then rebuild ``phi``.
    write_pressure : bool, optional
        OpenFOAM ``-writep``.  Solve the streamline Euler pressure.
    pressure_solver : SolverConfig or ILinearSolver, optional
        Linear solver for that pressure.  Defaults to ``solver``.

    Returns
    -------
    PotentialFlow
        Velocity, flux, potential, pressure and the two OpenFOAM error
        reports.
    """
    return PotentialFlowSolver(
        scheme,
        solver,
        config,
        pressure_solver=pressure_solver,
    ).initialize(
        velocity,
        pressure=pressure,
        potential=potential,
        initialise_boundary=initialise_boundary,
        write_pressure=write_pressure,
    )


def _zero_internal(velocity: CellField, initialise_boundary: bool) -> CellField:
    """Set the internal velocity to zero, optionally re-evaluating patches."""
    flow = replace(velocity, data=torch.zeros_like(velocity.data))
    if not flow.name:
        flow = flow.with_name(VELOCITY)
    boundary = flow.boundary
    evaluated = boundary is not None and boundary.values is not None
    if initialise_boundary or not evaluated:
        evaluations = evaluate_local_boundaries(flow)
        if boundary is not None:
            for name, condition in boundary.patches.items():
                if isinstance(
                    condition, (InletOutletBC, PressureInletOutletVelocityBC)
                ):
                    for patch in flow.grid.patches[name]:
                        if patch.num_faces:
                            # No flux exists yet; initialise as zero gradient.
                            evaluations[name, patch.kind, patch.side] = (
                                ZeroGradientBC().evaluate(flow, patch)
                            )
        flow = correct_boundary(flow, evaluations)
    return flow


def _pressure_field(velocity: CellField) -> CellField:
    """Pressure whose patch types are inferred from the velocity."""
    return CellField.zeros(
        velocity.grid,
        boundary_conditions=_inverted(velocity, fixed_becomes_gradient=True),
        name=PRESSURE,
        dimension=dimKinematicPressure,
    )


def _potential_field(pressure: CellField) -> CellField:
    """Velocity potential whose patch types are inferred from pressure."""
    return CellField.zeros(
        pressure.grid,
        boundary_conditions=_inverted(pressure, fixed_becomes_gradient=False),
        name=VELOCITY_POTENTIAL,
        dimension=dimVelocityPotential,
    )


def _inverted(
    field: CellField, *, fixed_becomes_gradient: bool
) -> dict[PatchName, BoundaryCondition]:
    """Swap fixed-value and zero-gradient patch types.

    ``fixed_becomes_gradient`` is the pressure inference from velocity:
    a patch that fixes the source becomes ``zeroGradient``.  The opposite
    flag is the potential inference from pressure.
    """
    boundary = field.boundary
    if boundary is None:
        raise ValueError(
            (field.name or "field") + " has no boundary conditions"
        )
    zero = field.data.new_zeros(())
    conditions: dict[PatchName, BoundaryCondition] = {}
    for name, condition in boundary.patches.items():
        if condition.fixes_value == fixed_becomes_gradient:
            conditions[name] = ZeroGradientBC()
        else:
            conditions[name] = DirichletBC(zero)
    return conditions


def _reference(
    field: CellField, cell: int | None, value: float | None, label: str
) -> tuple[int, float] | None:
    """``setRefCell`` when the field has no fixed-value patch."""
    if not needs_reference(field):
        return None
    if cell is None or value is None:
        raise ValueError(
            f"{label} needs a reference cell and value "
            + f"({label}RefCell, {label}RefValue)"
        )
    if not 0 <= cell < field.grid.num_cells:
        raise ValueError(
            f"{label} reference cell {cell} is outside "
            + f"0..{field.grid.num_cells - 1}"
        )
    return cell, float(value)


def _euler_pressure(
    velocity: CellField,
    phi: FaceField,
    pressure: CellField,
    scheme: IDiscretization,
    solver: SolverConfig | ILinearSolver,
    config: PotentialFlowConfig,
) -> tuple[CellField, PoissonSolution]:
    """Potential-flow pressure Poisson from filtered convection.

    Solves ``laplacian(p) + div(F & div(phi, U)) = 0``, where ``F``
    projects along the local velocity direction.
    """
    grid = velocity.grid
    # |U|^2, with a volume-averaged floor so a stagnant cell stays finite.
    magnitude = torch.sum(velocity.data * velocity.data, dim=-1)
    volume = grid.cell_volumes
    average = torch.sum(magnitude * volume) / torch.sum(volume)
    floor = small_like(magnitude)
    denominator = torch.maximum(magnitude + floor * average, floor)
    # Streamline projector U U^T / |U|^2.
    direction = (
        velocity.data.unsqueeze(2)
        * velocity.data.unsqueeze(1)
        / denominator.unsqueeze(-1).unsqueeze(-1)
    )
    # Convective acceleration, then its component along the local velocity.
    convected = scheme.fvc.div(phi, velocity)
    filtered = torch.einsum("cij,cj->ci", direction, convected)
    names = {} if pressure.boundary is None else pressure.boundary.patches
    carrier = CellField.zeros(
        grid,
        dimension=dimAcceleration,
        component_shape=(3,),
        boundary_conditions={name: ZeroGradientBC() for name in names},
        name=div_field_name(VELOCITY),
    ).with_data(filtered)
    # Right-hand side of laplacian(p) = -div(filtered).
    divergence = scheme.fvc.div(correct_boundary(carrier))

    def correct_pressure(current: CellField) -> CellField:
        evaluations = evaluate_local_boundaries(current)
        for name, condition in names.items():
            for patch in grid.patches[name]:
                if not patch.num_faces:
                    continue
                if isinstance(condition, FixedFluxPressureBC):
                    # The momentum flux constraint is not available during
                    # potential-flow initialisation; start with zero gradient.
                    evaluations[name, patch.kind, patch.side] = (
                        ZeroGradientBC().evaluate(current, patch)
                    )
                elif isinstance(condition, TotalPressureBC):
                    evaluations[name, patch.kind, patch.side] = (
                        condition.evaluate(current, patch, U=velocity, phi=phi)
                    )
                elif isinstance(condition, InletOutletBC):
                    evaluations[name, patch.kind, patch.side] = (
                        condition.evaluate(current, patch, phi=phi)
                    )
        return correct_boundary(current, evaluations)

    solved = solve_poisson(
        pressure,
        scheme,
        solver,
        n_non_orthogonal=config.n_non_orthogonal_correctors,
        rhs=-divergence,
        reference=_reference(
            pressure, config.p_ref_cell, config.p_ref_value, "p"
        ),
        correct_boundaries=correct_pressure,
    )
    return solved.field, solved


def _continuity(phi: FaceField) -> Float[Tensor, ""]:
    """``mag(div(phi))`` averaged with the cell volume as the weight."""
    grid = phi.grid
    divergence = gauss_div(grid, phi).reshape(-1)
    volume = grid.cell_volumes
    return torch.sum(divergence.abs() * volume) / torch.sum(volume)


def _velocity_error(velocity: CellField, phi: FaceField) -> Float[Tensor, ""]:
    """OpenFOAM interpolated-velocity error, one area per geometric face."""
    predicted = flux(velocity)
    squares = (predicted.single - phi.single).square().sum()
    squares = squares + (predicted.domain - phi.domain).square().sum()
    squares = squares + (
        (predicted.immersed_owner - phi.immersed_owner).square().sum()
    )
    return torch.sqrt(squares) / _area_sum(velocity.grid)


def _area_sum(grid: IGrid) -> Float[Tensor, ""]:
    """``sum(magSf)`` of internal, domain and owner-side immersed faces."""
    total = grid.internal.mag_Sf_s.sum()
    domain = grid.boundary_Sf(BoundaryKind.DOMAIN, FaceSide.OWNER)
    total = total + torch.linalg.vector_norm(domain, dim=-1).sum()
    if grid.boundary_side_size(BoundaryKind.IMMERSED):
        area = grid.boundary_Sf(BoundaryKind.IMMERSED, FaceSide.OWNER)
        total = total + torch.linalg.vector_norm(area, dim=-1).sum()
    return total
