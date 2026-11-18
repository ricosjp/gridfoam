"""Shared assembly, wall treatment and nut refresh for turbulence transport."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping

import torch
from jaxtyping import Float, Int
from phlower_tensor import PhlowerDimensionTensor
from torch import Tensor

from gridfoam.algorithm.result import SolveRecord
from gridfoam.boundary.conditions.basic import ZeroGradientBC
from gridfoam.boundary.conditions.flow import InletOutletBC
from gridfoam.boundary.conditions.wall import (
    EpsilonWallFunctionBC,
    NutKWallFunctionBC,
    NutUSpaldingWallFunctionBC,
    wall_cell_dissipation,
    weighted_cell_mean,
)
from gridfoam.boundary.correct import (
    correct_boundary,
    evaluate_local_boundaries,
)
from gridfoam.boundary.flow import correct_inlet_outlet
from gridfoam.core.fields import CellField, FaceField, require_boundary
from gridfoam.core.grid.interface import IGrid
from gridfoam.equation.helper import find_relaxation_factor, weighted_sum
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.div import gauss_div
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.linalg.performance import SolverPerformance
from gridfoam.linalg.solve import solve
from gridfoam.meta.config.property import (
    TurbulenceConfig,
)
from gridfoam.meta.enums import EquationName, SolverGradMode
from gridfoam.meta.field_names import (
    NU_EFF,
    NU_MOLECULAR,
    NUT,
    VELOCITY,
    FieldName,
)
from gridfoam.meta.term_names import TermName
from gridfoam.physics.turbulence._tensor import dev_two_symm, double_dot
from gridfoam.physics.turbulence.closure import (
    molecular_viscosity,
    turbulent_viscosity,
)
from gridfoam.physics.turbulence.models import model_info
from gridfoam.physics.turbulence.state import TurbulenceState
from gridfoam.utils.dimensions import dimViscosity
from gridfoam.utils.safe import small_like

logger = logging.getLogger(__name__)


def vector_laplacian(
    velocity: CellField, phi: FaceField, scheme: IDiscretization
) -> Float[Tensor, " C 3"]:
    """Explicit vector Laplacian of velocity.

    Boundary-corrects ``velocity``, selects the ``laplacian(U)`` scheme,
    and returns the cell-centred result used for example by the SAS von
    Karman length (OpenFOAM ``fvc::laplacian(U)``).

    Parameters
    ----------
    velocity : CellField
        Velocity corrected on inlet and outlet patches before the
        operator.
    phi : FaceField
        Scalar volume flux used by that inlet and outlet correction.
    scheme : IDiscretization
        Discretisation that selects ``laplacian(U)``.

    Returns
    -------
    Tensor
        Cell-centred vector Laplacian of shape ``(cells, 3)``.
    """
    corrected = correct_inlet_outlet(velocity, phi)
    selected = scheme.laplacian_scheme(velocity.name or VELOCITY)
    return scheme.operators.laplacian(selected).evaluate(corrected)


def strain_production(
    gradient: Float[Tensor, " C 3 3"],
) -> Float[Tensor, " C"]:
    """Turbulent kinetic-energy production factor ``G / nu``.

    Contracts the velocity gradient with its traceless twice-symmetric
    part so that ``nut * result`` is the Boussinesq production ``G``.
    Matches OpenFOAM ``grad(U) && devTwoSymm(grad(U))``.

    Parameters
    ----------
    gradient : Tensor
        Velocity gradient, shape ``(cells, 3, 3)``.

    Returns
    -------
    Tensor
        One production-over-viscosity value per cell.
    """
    return double_dot(gradient, dev_two_symm(gradient))


def velocity_gradient(
    velocity: CellField, phi: FaceField, scheme: IDiscretization
) -> Float[Tensor, " C 3 3"]:
    """Cell gradient of the boundary-corrected velocity.

    Parameters
    ----------
    velocity : CellField
        Momentum unknown. Corrected with ``phi`` before the gradient.
    phi : FaceField
        Face flux used by inlet/outlet boundary conditions.
    scheme : IDiscretization
        ``grad(U)`` scheme.

    Returns
    -------
    Tensor
        ``grad(U)``, shape ``(n_cells, 3, 3)``.
    """
    corrected = correct_inlet_outlet(velocity, phi)
    return scheme.fvc.grad(corrected)


def gradient_or_none(
    model: TurbulenceConfig,
    velocity: CellField,
    phi: FaceField,
    scheme: IDiscretization,
) -> Float[Tensor, " C 3 3"] | None:
    """Velocity gradient when the model lists ``needs_gradient``.

    Parameters
    ----------
    model : TurbulenceConfig
        Looked up in ``TURBULENCE_MODEL_INFO``.
    velocity : CellField
        Velocity passed to :func:`velocity_gradient` when required.
    phi : FaceField
        Scalar volume flux used to correct inlet/outlet boundaries.
    scheme : IDiscretization
        ``grad(U)`` scheme.

    Returns
    -------
    Tensor or None
        ``grad(U)``, or ``None`` for models that do not read it.
    """
    if model_info(model).needs_gradient:
        return velocity_gradient(velocity, phi, scheme)
    return None


def reuse_viscosity(
    model: TurbulenceConfig,
    state: TurbulenceState,
    velocity: CellField,
    phi: FaceField,
    scheme: IDiscretization,
) -> TurbulenceState:
    """Return stored ``nu_eff``, or build ``nut`` and ``nu_eff`` once.

    A state that already carries ``nu_eff`` is returned unchanged, so a
    later iteration keeps the viscosity written by the previous
    correction. The first call builds it from the closure.

    Parameters
    ----------
    model : TurbulenceConfig
        Incompressible turbulence model.
    state : TurbulenceState
        Molecular viscosity and any transported fields.
    velocity : CellField
        Velocity used by the closure; inlet/outlet boundaries are
        corrected before evaluating a required gradient.
    phi : FaceField
        Scalar volume flux used to correct inlet/outlet boundaries.
    scheme : IDiscretization
        ``fvSchemes`` for that gradient.

    Returns
    -------
    TurbulenceState
        ``state`` with ``nut`` and ``nu_eff`` filled in.
    """
    if state.nu_eff is not None:
        return state
    return rebuild_nut_state(
        model,
        state,
        velocity,
        phi,
        gradient=gradient_or_none(model, velocity, phi, scheme),
        performances=state.performances,
    )


def velocity_divergence(phi: FaceField) -> Float[Tensor, " C"]:
    """Cell divergence of the face flux.

    Parameters
    ----------
    phi : FaceField
        Scalar volumetric flux.

    Returns
    -------
    Tensor
        ``div(phi)``, one value per cell.

    Raises
    ------
    ValueError
        ``div(phi)`` is not one value per cell.
    """
    divergence = gauss_div(phi.grid, phi)
    if divergence.shape != (phi.grid.num_cells,):
        raise ValueError("div(phi) must be one value per cell")
    return divergence


def correct_dissipation(
    field: CellField, *, phi: FaceField, nu: CellField, k: CellField
) -> CellField:
    """Evaluate the epsilon wall function from the near-wall layer.

    Parameters
    ----------
    field : CellField
        Dissipation field whose boundary values are evaluated.
    phi : FaceField
        Scalar volume flux used by ``inletOutlet`` patches.
    nu : CellField
        Molecular viscosity read by the epsilon wall function.
    k : CellField
        Turbulent kinetic energy read by the epsilon wall function.

    Returns
    -------
    CellField
        ``field`` after the wall function and inlet/outlet update.
    """
    evaluations = evaluate_local_boundaries(field)
    if field.boundary is not None and not field.calculated:
        wall = wall_cell_dissipation(field, nu=nu, k=k)
        cell_values = (
            field.data
            if wall is None
            else torch.where(wall[1], wall[0], field.data)
        )
        for name, condition in field.boundary.patches.items():
            for patch in field.grid.patches[name]:
                if not patch.num_faces:
                    continue
                key = (name, patch.kind, patch.side)
                if isinstance(condition, EpsilonWallFunctionBC):
                    evaluations[key] = condition.evaluate(
                        field, patch, cell_values=cell_values
                    )
                elif isinstance(condition, InletOutletBC):
                    evaluations[key] = condition.evaluate(field, patch, phi=phi)
    return correct_boundary(field, evaluations)


def wall_generation(
    generation: Float[Tensor, " C"],
    velocity: CellField,
    nu: CellField,
    nut: CellField,
    k: CellField,
    transported: CellField,
) -> Float[Tensor, " C"]:
    """Override production in wall cells with the wall-shear work.

    Each ``epsilonWallFunction`` face contributes
    ``|Sf| (nu + nut_w) |U_t| / s * u_k Lambda / kappa``, the discrete wall
    shear times the log-layer velocity gradient integrated over the cell.
    The sum is divided by the same weight as the wall dissipation, so the
    two balance in equilibrium. ``nut_w`` is the face value of ``nut``,
    ``U_t`` the tangential velocity relative to the wall and ``s`` the
    axial distance, so a grazing axis stays finite. Cells without a
    weighted face keep ``generation``.

    Parameters
    ----------
    generation : Tensor
        Production kept in cells that have no weighted wall face.
    velocity : CellField
        Velocity used to form the tangential speed relative to the wall.
    nu : CellField
        Molecular viscosity added to the wall eddy viscosity.
    nut : CellField
        Eddy viscosity whose face value enters the wall shear.
    k : CellField
        Turbulent kinetic energy used to form the log-layer weight.
    transported : CellField
        Field whose boundary lists the ``epsilonWallFunction`` patches.

    Returns
    -------
    Tensor
        Production, with wall cells replaced by the shear work.
    """
    boundary = transported.boundary
    if boundary is None:
        return generation
    total = torch.zeros_like(generation)
    weight = torch.zeros_like(generation)
    for name, condition in boundary.patches.items():
        if not isinstance(condition, EpsilonWallFunctionBC):
            continue
        for patch in velocity.grid.patches[name]:
            if patch.num_faces == 0:
                continue
            cells = patch.adj_cells
            normal = patch.wall_normal
            wall_u = require_boundary(velocity).psi.boundary_side(
                patch.kind, patch.side
            )[patch.idx]
            relative_u = velocity.data[cells] - wall_u
            tangential = (
                relative_u
                - (relative_u * normal).sum(dim=-1, keepdim=True) * normal
            )
            face_nut = require_boundary(nut).psi.boundary_side(
                patch.kind, patch.side
            )[patch.idx]
            shear = (nu.data[cells] + face_nut) * torch.linalg.vector_norm(
                tangential, dim=-1
            )
            # A snapped cell centre has no axial gradient to the wall.
            on_wall = patch.mag_d > 0
            safe_s = torch.where(on_wall, patch.mag_d, torch.ones_like(shear))
            shear = torch.where(
                on_wall, shear / safe_s, torch.zeros_like(shear)
            )
            layer = condition.face_layer(patch, nu=nu, k=k)
            value = (
                patch.mag_Sf
                * shear
                * layer.u_k
                * layer.log_weight
                / condition.kappa
            )
            total = total.index_add(0, cells, value)
            weight = weight.index_add(0, cells, layer.weight)
    mean, has_wall = weighted_cell_mean(total, weight)
    return torch.where(has_wall, mean, generation)


def clamp_and_correct(
    field: CellField,
    floor: float,
    phi: FaceField,
    correct_boundaries: Callable[[CellField], CellField] | None = None,
) -> CellField:
    """Bound the internal field from below, then correct its boundary.

    As in OpenFOAM ``bound``, a nonpositive cell takes the face average of
    the clamped field around it rather than the floor itself, so one
    undershoot does not turn into a near-zero value.

    Parameters
    ----------
    field : CellField
        Scalar field bounded from below in the internal cells.
    floor : float
        Lower limit, raised to a tiny positive value when positive.
    phi : FaceField
        Scalar volume flux used by the default boundary correction.
    correct_boundaries : callable, optional
        Boundary update used instead of the inlet and outlet correction.

    Returns
    -------
    CellField
        Bounded field with its boundary corrected.
    """
    limit = field.data.new_tensor(floor)
    if floor > 0.0:
        limit = torch.maximum(limit, small_like(field.data))
    clamped = torch.clamp(field.data, min=limit)
    average = torch.maximum(_face_average(field.grid, clamped), limit)
    data = torch.where(field.data > 0, clamped, average)
    bounded = field.with_data(data)
    if correct_boundaries is None:
        return correct_inlet_outlet(bounded, phi)
    return correct_boundaries(bounded)


def _face_average(grid: IGrid, values: Float[Tensor, " C"]) -> Tensor:
    """Area-weighted mean of linearly interpolated internal-face values.

    A cell without internal faces keeps its own value.
    """
    internal = grid.internal
    owner, neighbour = internal.owner_s, internal.neighbour_s
    weight = internal.w_s
    face = weight * values[owner] + (1.0 - weight) * values[neighbour]
    area = internal.mag_Sf_s
    total = torch.zeros_like(values)
    total = total.index_add(0, owner, area * face)
    total = total.index_add(0, neighbour, area * face)
    measure = torch.zeros_like(values)
    measure = measure.index_add(0, owner, area)
    measure = measure.index_add(0, neighbour, area)
    has_faces = measure > 0
    safe = torch.where(has_faces, measure, torch.ones_like(measure))
    return torch.where(has_faces, total / safe, values)


def extrapolated(
    like: CellField,
    data: Float[Tensor, " C"],
    name: FieldName,
    dimension: PhlowerDimensionTensor = dimViscosity,
) -> CellField:
    """Scalar field with ``zeroGradient`` on every patch.

    Parameters
    ----------
    like : CellField
        Field whose mesh is copied.
    data : Tensor
        Internal scalar values, one per cell.
    name : FieldName
        Name stored on the returned field.
    dimension : PhlowerDimensionTensor, optional
        Field dimension, defaulting to kinematic viscosity.

    Returns
    -------
    CellField
        New scalar field holding ``data`` and zero-gradient boundaries.
    """
    patches = {patch: ZeroGradientBC() for patch in like.grid.patches}
    field = CellField.zeros(
        like.grid,
        boundary_conditions=patches,
        name=name,
        dimension=dimension,
    )
    return correct_boundary(field.with_data(data))


def require_scalar(field: CellField | None, name: FieldName) -> CellField:
    """Return ``field`` when it is a named scalar.

    Parameters
    ----------
    field : CellField, optional
        Candidate transported variable.
    name : FieldName
        Fixed name of the transported variable.

    Returns
    -------
    CellField
        The same field.

    Raises
    ------
    ValueError
        ``field`` is missing, not scalar, or named differently.
    """
    if field is None or not field.is_scalar:
        raise ValueError(f"{name} must be a scalar cell field")
    if field.name != name:
        raise ValueError(f"{name} requires the field name {name}")
    return field


type PinnedCells = tuple[Int[Tensor, " K"], Float[Tensor, " K *s"]]


def pin_wall_cells(
    field: CellField, phi: FaceField, *, nu: CellField, k: CellField
) -> tuple[CellField, PinnedCells | None]:
    """Write wall-function cell values and return the cells to constrain.

    Parameters
    ----------
    field : CellField
        Dissipation updated in cells adjacent to an epsilon wall.
    phi : FaceField
        Scalar volume flux used while correcting the boundary.
    nu : CellField
        Molecular viscosity read by the wall function.
    k : CellField
        Turbulent kinetic energy read by the wall function.

    Returns
    -------
    field : CellField
        Dissipation, with wall-cell values written when an epsilon wall
        is present.
    fixed : tuple of Tensor or None
        Indices and values of the pinned cells, or ``None`` when no
        wall cell is constrained.
    """
    fixed = _wall_fixed_values(field, nu=nu, k=k)
    if fixed is None:
        return field, None
    cells, values = fixed
    updated = field.with_data(field.data.index_copy(0, cells, values))
    return correct_dissipation(updated, phi=phi, nu=nu, k=k), fixed


def _wall_fixed_values(
    field: CellField, *, nu: CellField, k: CellField
) -> PinnedCells | None:
    """Cell dissipation of every cell with an epsilon wall face."""
    wall = wall_cell_dissipation(field, nu=nu, k=k)
    if wall is None:
        return None
    values, has_wall = wall
    cells = torch.nonzero(has_wall).flatten()
    return cells, values[cells]


def solve_transport(
    field: CellField,
    terms: Mapping[TermName, FvMatrix],
    phi: FaceField,
    solution: ISolverProvider,
    operators: Mapping[tuple[EquationName, TermName], Tensor],
    *,
    equation_name: EquationName,
    final: bool,
    floor: float,
    correct_boundaries: Callable[[CellField], CellField] | None = None,
    fixed: PinnedCells | None = None,
    grad_mode: SolverGradMode = SolverGradMode.ADJOINT,
) -> tuple[CellField, SolverPerformance]:
    """Weight, relax, pin walls, solve and bound one scalar transport field.

    ``equation_name`` selects weights; ``field.name`` selects solver settings.
    Evaluated boundary-cell constraints and explicit wall-function values
    are imposed after relaxation, including rows with a zero diagonal.

    Parameters
    ----------
    field : CellField
        Scalar unknown whose name selects the solver and relaxation.
    terms : mapping of TermName to FvMatrix
        Unweighted term matrices in assembly order.
    phi : FaceField
        Scalar volume flux used when the solved field is bounded.
    solution : ISolverProvider
        Solver and relaxation settings selected by ``field.name``.
    operators : mapping of (equation name, term) to Tensor
        Weights for ``equation_name``, leaving unbound terms at one.
    equation_name : EquationName
        Equation identity that selects the operator weights.
    final : bool
        Whether to use the ``Final`` solver and relaxation entries.
    floor : float
        Lower bound passed to the clamp after the solve.
    correct_boundaries : callable, optional
        Boundary update after the bound, or inlet and outlet correction
        when omitted.
    fixed : tuple of Tensor, optional
        Extra cell indices and values imposed after relaxation.
    grad_mode : SolverGradMode, optional
        ``adjoint`` uses one transposed solve, and ``unrolled``
        records a Krylov iteration.

    Returns
    -------
    field : CellField
        Solved scalar field after the bound and boundary correction.
    performance : SolverPerformance
        Report from the linear solve.
    """
    matrix = weighted_sum(equation_name, terms, operators)
    factor = find_relaxation_factor(
        solution.relaxation_factors.equations, field.name, final=final
    )
    if factor is not None:
        matrix = matrix.relaxed(factor, field.data)
    boundary = field.boundary
    if boundary is not None and boundary.values is not None:
        matrix = matrix.with_fixed_values(
            boundary.values.fixed_cells, boundary.values.fixed_values
        )
    if fixed is not None:
        cells, values = fixed
        matrix = matrix.with_fixed_values(cells, values)
    config = solution.solver(field.name, final=final)
    logger.info("Solving for %s", field.name)
    values, performance = solve(matrix, config, field.data, grad_mode=grad_mode)
    performance.log(field.name)
    solved = field.with_data(values)
    return clamp_and_correct(
        solved, floor, phi, correct_boundaries
    ), performance


def rebuild_nut_state(
    model: TurbulenceConfig,
    state: TurbulenceState,
    velocity: CellField,
    phi: FaceField,
    *,
    k: CellField | None = None,
    epsilon: CellField | None = None,
    nu_tilda: CellField | None = None,
    gradient: Float[Tensor, " C 3 3"] | None = None,
    performances: tuple[SolveRecord, ...] = (),
) -> TurbulenceState:
    """Rebuild ``nut`` and a boundary-corrected ``nuEff``.

    Parameters
    ----------
    model : TurbulenceConfig
        Closure used to compute ``nut``.
    state : TurbulenceState
        Previous state supplying ``nu`` and the wall distance.
    velocity : CellField
        Velocity passed to the ``nut`` boundary correction.
    phi : FaceField
        Scalar volume flux used by inlet and outlet patches.
    k : CellField, optional
        Turbulent kinetic energy, or ``state.k`` when omitted.
    epsilon : CellField, optional
        Dissipation, or ``state.epsilon`` when omitted.
    nu_tilda : CellField, optional
        Modified viscosity, or ``state.nu_tilda`` when omitted.
    gradient : Tensor, optional
        Velocity gradient of shape ``(cells, 3, 3)`` for the closure.
    performances : tuple of SolveRecord, optional
        Linear-solve records stored on the returned state.

    Returns
    -------
    TurbulenceState
        State carrying the chosen fields, rebuilt ``nut`` and ``nuEff``.
    """
    k = state.k if k is None else k
    epsilon = state.epsilon if epsilon is None else epsilon
    nu_tilda = state.nu_tilda if nu_tilda is None else nu_tilda
    nut = turbulent_viscosity(
        model,
        state.nu,
        k=k,
        epsilon=epsilon,
        nu_tilda=nu_tilda,
        wall_distance=state.wall_distance,
        gradient=gradient,
    )
    nut = _correct_nut_boundary(
        nut, state.nut, velocity=velocity, phi=phi, nu=state.nu, k=k
    )
    molecular = molecular_viscosity(model, state.nu, velocity, gradient)
    molecular = extrapolated(molecular, molecular.data, NU_MOLECULAR)
    nu_eff = (molecular + nut).with_name(NU_EFF)
    return TurbulenceState(
        state.nu,
        k,
        epsilon,
        nu_tilda,
        state.wall_distance,
        nut,
        nu_eff,
        performances,
    )


def lagged_nut(
    model: TurbulenceConfig,
    state: TurbulenceState,
    velocity: CellField,
    phi: FaceField,
    gradient: Float[Tensor, " C 3 3"],
    k: CellField | None,
    epsilon: CellField | None,
) -> CellField:
    """Eddy viscosity lagged from the previous corrector, else recomputed.

    Parameters
    ----------
    model : TurbulenceConfig
        Closure used when ``state.nut`` has not been stored yet.
    state : TurbulenceState
        Previous turbulence state.
    velocity : CellField
        Velocity used by the closure; inlet/outlet boundaries are
        corrected before evaluating a required gradient.
    phi : FaceField
        Scalar volume flux used to correct inlet/outlet boundaries.
    gradient : Tensor
        Velocity gradient already computed by the transport equation.
    k : CellField or None
        Turbulent kinetic energy already updated in this corrector.
    epsilon : CellField or None
        Dissipation already updated in this corrector.

    Returns
    -------
    CellField
        Boundary-corrected ``nut``.
    """
    if state.nut is not None:
        return _correct_nut_boundary(
            state.nut, state.nut, velocity=velocity, phi=phi, nu=state.nu, k=k
        )
    nut = turbulent_viscosity(
        model,
        state.nu,
        k=k,
        epsilon=epsilon,
        nu_tilda=state.nu_tilda,
        wall_distance=state.wall_distance,
        gradient=gradient,
    )
    return _correct_nut_boundary(
        nut, state.nut, velocity=velocity, phi=phi, nu=state.nu, k=k
    )


def _correct_nut_boundary(
    nut: CellField,
    template: CellField | None,
    *,
    velocity: CellField,
    phi: FaceField,
    nu: CellField,
    k: CellField | None,
) -> CellField:
    """Evaluate the configured ``nut`` wall function or extrapolate."""
    if template is None or template.boundary is None:
        return extrapolated(nut, nut.data, NUT)
    configured = nut.with_boundary_conditions(template.boundary.patches)
    evaluations = evaluate_local_boundaries(configured)
    for name, condition in template.boundary.patches.items():
        for patch in configured.grid.patches[name]:
            if not patch.num_faces:
                continue
            key = (name, patch.kind, patch.side)
            if isinstance(condition, NutKWallFunctionBC):
                if k is None:
                    raise ValueError("nutkWallFunction requires k")
                evaluations[key] = condition.evaluate(
                    configured, patch, nu=nu, k=k
                )
            elif isinstance(condition, NutUSpaldingWallFunctionBC):
                evaluations[key] = condition.evaluate(
                    configured, patch, U=velocity, nu=nu
                )
            elif isinstance(condition, InletOutletBC):
                evaluations[key] = condition.evaluate(
                    configured, patch, phi=phi
                )
    return correct_boundary(configured, evaluations)
