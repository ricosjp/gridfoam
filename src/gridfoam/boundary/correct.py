"""Assemble evaluated boundary conditions into face values and coefficients.

``correct_boundary`` is OpenFOAM ``correctBoundaryConditions`` plus
the later ``valueInternalCoeffs`` / ``gradientInternalCoeffs`` queries.
The snapshot is stored on ``CellField.boundary`` as
``BoundaryEvaluation``.  Explicit schemes read ``psi``; implicit
schemes read the coefficient face fields.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import final

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.boundary.conditions.basic import (
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.interfaces import (
    BoundaryCondition,
    BoundaryInputs,
    CoupledBoundaryCondition,
    Evaluation,
    EvaluationKey,
    LocalBoundaryCondition,
    MixedHistory,
    RelaxedBoundaryCondition,
)
from gridfoam.core.fields.boundary import (
    NO_CONDITIONS,
    NO_HISTORY,
    BoundaryEvaluation,
    BoundaryField,
)
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import BoundaryKind
from gridfoam.meta.field_names import FieldName
from gridfoam.utils.broadcast import broadcast_to
from gridfoam.utils.dimensions import PhlowerDimensionTensor, dimLength, dimless

# Local stand-ins for coupled condition types whose inputs are unavailable.
type Substitutes = Mapping[type[BoundaryCondition], LocalBoundaryCondition]


def _active_conditions(
    field: CellField,
) -> Mapping[PatchName, BoundaryCondition]:
    if field.calculated or field.boundary is None:
        return NO_CONDITIONS
    return field.boundary.patches


def evaluate_local_boundaries(
    field: CellField,
) -> dict[EvaluationKey, Evaluation]:
    """Evaluate conditions that need no other fields.

    Add results of coupled conditions to this dictionary, keyed by
    ``(patch name, boundary kind, face side)``, before passing it to
    ``correct_boundary``. Empty patches need no result. Calculated
    fields retain their data.

    Parameters
    ----------
    field : CellField
        Field whose local patch conditions are evaluated.

    Returns
    -------
    dict of EvaluationKey to Evaluation
        Results for nonempty local conditions, or an empty dictionary
        for a calculated field or missing boundary data.
    """
    evaluated: dict[EvaluationKey, Evaluation] = {}
    for name, condition in _active_conditions(field).items():
        if (
            not isinstance(condition, LocalBoundaryCondition)
            or not condition.evaluated
        ):
            continue
        for patch_side in field.grid.patches[name]:
            if patch_side.num_faces:
                evaluated[name, patch_side.kind, patch_side.side] = (
                    condition.evaluate(field, patch_side)
                )
    return evaluated


def evaluate_boundaries(
    field: CellField,
    inputs: BoundaryInputs | None = None,
    *,
    substitutes: Substitutes | None = None,
) -> dict[EvaluationKey, Evaluation]:
    """Evaluate every patch condition, coupled ones from ``inputs``.

    This only previews the coefficients. Use :func:`correct_coupled_boundary`
    to keep the relaxation history in the returned field.

    Parameters
    ----------
    field : CellField
        Field whose patch conditions are evaluated.
    inputs : BoundaryInputs, optional
        Fields, fluxes and constants coupled conditions may read. Omitted
        inputs are empty, so only local conditions succeed.
    substitutes : Substitutes, optional
        Local conditions evaluated in place of a coupled condition type,
        for a caller that cannot supply its inputs yet.

    Returns
    -------
    dict of EvaluationKey to Evaluation
        Results for every nonempty patch side, or an empty dictionary for
        a calculated field or missing boundary data.

    Raises
    ------
    ValueError
        A coupled condition needs an input that ``inputs`` lacks.
    """
    evaluated, _ = _evaluate(field, inputs, substitutes)
    return evaluated


def _evaluate(
    field: CellField,
    inputs: BoundaryInputs | None,
    substitutes: Substitutes | None,
) -> tuple[dict[EvaluationKey, Evaluation], dict[EvaluationKey, MixedHistory]]:
    """Compute the next patch state without modifying the input field."""
    history: dict[EvaluationKey, MixedHistory] = {}
    evaluated = evaluate_local_boundaries(field)
    inputs = BoundaryInputs() if inputs is None else inputs
    substitutes = {} if substitutes is None else substitutes
    for name, condition in _active_conditions(field).items():
        if not isinstance(condition, CoupledBoundaryCondition):
            continue
        substitute = substitutes.get(type(condition))
        for patch_side in field.grid.patches[name]:
            if not patch_side.num_faces:
                continue
            key = (name, patch_side.kind, patch_side.side)
            evaluated[key], state = _evaluate_side(
                field, patch_side, inputs, condition, substitute
            )
            if state is not None:
                history[key] = state
    return evaluated, history


def _evaluate_side(
    field: CellField,
    patch: PatchFaces,
    inputs: BoundaryInputs,
    condition: CoupledBoundaryCondition,
    substitute: LocalBoundaryCondition | None,
) -> tuple[Evaluation, MixedHistory | None]:
    """Substitutes supply local coefficients and start no history."""
    if substitute is not None:
        return substitute.evaluate(field, patch), None
    if isinstance(condition, RelaxedBoundaryCondition):
        return condition.evaluate_update(field, patch, inputs)
    return condition.evaluate_with(field, patch, inputs), None


def correct_coupled_boundary(
    field: CellField,
    inputs: BoundaryInputs | None = None,
    *,
    substitutes: Substitutes | None = None,
) -> CellField:
    """Evaluate every patch condition from ``inputs`` and assemble them.

    This is the single entry point for fields whose conditions read other
    fields: the caller states what it can supply, and each condition
    takes what it needs. Each returned field carries its own updated
    patch history. Reusing the input field repeats the same correction.

    Parameters
    ----------
    field : CellField
        Field whose boundary is corrected.
    inputs : BoundaryInputs, optional
        Fields, fluxes and constants coupled conditions may read.
    substitutes : Substitutes, optional
        Local conditions evaluated in place of a coupled condition type.

    Returns
    -------
    CellField
        ``field`` with ``BoundaryEvaluation`` stored on ``boundary``.

    Raises
    ------
    ValueError
        A coupled condition needs an input that ``inputs`` lacks.
    """
    evaluated, history = _evaluate(field, inputs, substitutes)
    return _assemble(
        field, evaluated, MappingProxyType(history) if history else NO_HISTORY
    )


def correct_boundary(
    field: CellField,
    evaluations: Mapping[EvaluationKey, Evaluation] | None = None,
) -> CellField:
    """Assemble patch results and store ``BoundaryEvaluation``.

    ``evaluations`` contains ``(fraction, ref_value, ref_gradient)`` for
    each nonempty, non-EmptyBC patch side. No coupled fields are read here.
    If omitted, only conditions requiring no other fields are evaluated;
    use :func:`correct_coupled_boundary` for fields with coupled ones.

    ``EmptyBC`` retains the adjacent cell value with zero coefficients.
    A calculated field keeps its existing boundary data unchanged.

    Parameters
    ----------
    field : CellField
        Field whose boundary is assembled.
    evaluations : mapping of EvaluationKey to Evaluation, or None, optional
        Patch results, or local conditions only when omitted.

    Returns
    -------
    CellField
        ``field`` with ``BoundaryEvaluation`` stored on ``boundary``.

    Raises
    ------
    ValueError
        A mixed boundary at zero distance needs a cell constraint.
    """
    if evaluations is None:
        evaluations = evaluate_local_boundaries(field)
    return _assemble(field, evaluations, NO_HISTORY)


def _assemble(
    field: CellField,
    evaluations: Mapping[EvaluationKey, Evaluation],
    history: Mapping[EvaluationKey, MixedHistory],
) -> CellField:
    """Publish face coefficients and their history in one field snapshot."""
    if field.calculated:
        return field
    conditions = _active_conditions(field)
    psi = _extrapolated_faces(field)
    coefficients = _Coefficients.empty(field)
    implicit = True
    fixed_cells: list[Tensor] = []
    fixed_distances: list[Tensor] = []
    fixed_values: list[Tensor] = []
    fixed_faces: list[tuple[PatchFaces, Tensor]] = []

    for name, patch_sides in field.grid.patches.items():
        condition = conditions[name]
        implicit = implicit and condition.implicit
        for patch_side in patch_sides:
            if patch_side.num_faces == 0:
                continue
            owner = field.data[patch_side.adj_cells]
            if not condition.evaluated:
                zero = torch.zeros_like(owner)
                coefficients = coefficients.scatter(
                    patch_side, zero, zero, zero, zero
                )
                continue
            evaluation = evaluations[name, patch_side.kind, patch_side.side]
            a_v, b_v, a_g, b_g = _linear_coefficients(
                owner, patch_side, evaluation
            )
            psi = psi.scatter_boundary_side(
                patch_side.kind,
                patch_side.side,
                patch_side.idx,
                a_v * owner + b_v,
            )
            coefficients = coefficients.scatter(patch_side, a_v, b_v, a_g, b_g)

            selected = _fixed_face_indices(patch_side, evaluation)
            if selected is not None:
                fixed_faces.append((patch_side, selected))
                fixed_cells.append(patch_side.adj_cells[selected])
                fixed_distances.append(patch_side.mag_d[selected])
                fixed_values.append(evaluation[1][selected])

    cells, values = _nearest_fixed_cells(
        field, fixed_cells, fixed_distances, fixed_values
    )
    evaluated = BoundaryEvaluation(
        psi,
        coefficients.value_internal,
        coefficients.value_boundary,
        coefficients.gradient_internal,
        coefficients.gradient_boundary,
        cells,
        values,
        implicit,
        tuple(fixed_faces),
    )
    return replace(
        field, boundary=BoundaryField(conditions, evaluated, history)
    )


def _fixed_face_indices(
    patch: PatchFaces, evaluation: Evaluation
) -> Tensor | None:
    """Only fully Dirichlet immersed faces can impose a cell value."""
    if patch.kind is BoundaryKind.DOMAIN:
        return None
    fraction, _, _ = evaluation
    full = fraction.reshape(patch.num_faces, -1).amin(dim=1) == 1
    indices = torch.nonzero(patch.near_boundary & full, as_tuple=True)[0]
    return indices if indices.numel() else None


def _linear_coefficients(
    owner: Float[Tensor, " Fp *s"],
    patch_side: PatchFaces,
    evaluation: Evaluation,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``psi_b = a_v psi_O + b_v`` and ``snGrad = a_g psi_O + b_g``.

    A face with ``fraction`` one that is snapped (near the boundary or
    at zero distance) takes the reference value with no gradient
    coupling to the owner.

    Raises
    ------
    ValueError
        A mixed boundary at zero distance needs a cell constraint.
    """
    fraction, ref_value, ref_gradient = evaluation
    weight = broadcast_to(fraction, owner)
    value = broadcast_to(ref_value, owner)
    gradient = broadcast_to(ref_gradient, owner)
    distance = broadcast_to(patch_side.mag_d, owner)
    near = broadcast_to(patch_side.near_boundary, owner)
    snapped = (weight == 1) & (near | (distance == 0))
    if ((distance == 0) & (weight != 0) & (weight != 1)).any():
        raise ValueError(
            "A mixed boundary at zero distance needs a cell constraint"
        )
    safe_distance = torch.where(
        distance == 0, torch.ones_like(distance), distance
    )
    inverse = torch.where(
        snapped, torch.zeros_like(distance), weight / safe_distance
    )
    a_v = 1.0 - weight
    b_v = weight * value + (1.0 - weight) * distance * gradient
    a_g = -inverse
    b_g = inverse * value + (1.0 - weight) * gradient
    return a_v, b_v, a_g, b_g


@final
@dataclass(frozen=True)
class _Coefficients:
    """Boundary coefficients of the value and the normal gradient."""

    value_internal: FaceField
    value_boundary: FaceField
    gradient_internal: FaceField
    gradient_boundary: FaceField

    @classmethod
    def empty(cls, field: CellField) -> _Coefficients:
        """Start from unit value weight and zeros, in the right dimensions."""
        return cls(
            _filled_boundary_faces(field, 1.0, dimless),
            _filled_boundary_faces(field, 0.0, field.dimension),
            _filled_boundary_faces(field, 0.0, dimless / dimLength),
            _filled_boundary_faces(field, 0.0, field.dimension / dimLength),
        )

    def scatter(
        self,
        patch_side: PatchFaces,
        a_v: Tensor,
        b_v: Tensor,
        a_g: Tensor,
        b_g: Tensor,
    ) -> _Coefficients:
        """Write the coefficients of one patch side."""
        kind, side, idx = patch_side.kind, patch_side.side, patch_side.idx
        return _Coefficients(
            self.value_internal.scatter_boundary_side(kind, side, idx, a_v),
            self.value_boundary.scatter_boundary_side(kind, side, idx, b_v),
            self.gradient_internal.scatter_boundary_side(kind, side, idx, a_g),
            self.gradient_boundary.scatter_boundary_side(kind, side, idx, b_g),
        )


def zero_gradient_field(
    grid: IGrid,
    data: Float[Tensor, " C *s"],
    dimension: PhlowerDimensionTensor,
    *,
    name: FieldName,
) -> CellField:
    """Field holding ``data`` with ``zeroGradient`` on every patch.

    The boundary is evaluated, so each face takes its adjacent cell value.

    Parameters
    ----------
    grid : IGrid
        Mesh of the field.
    data : Tensor
        Cell values; trailing axes set the component shape.
    dimension : PhlowerDimensionTensor
        Physical dimension of the field.
    name : FieldName
        Name stored on the field.

    Returns
    -------
    CellField
        Field with zero-gradient boundaries already evaluated.
    """
    patches = {patch: ZeroGradientBC() for patch in grid.patches}
    field = CellField.zeros(
        grid,
        dimension,
        tuple(data.shape[1:]),
        boundary_conditions=patches,
        name=name,
    )
    return correct_boundary(field.with_data(data))


def apply_fixed_cells(field: CellField) -> CellField:
    """Impose snapped immersed Dirichlet values on the adjacent cells.

    The cached boundary is unchanged: those faces already hold the
    imposed value, and other faces still match the untouched cells.

    Parameters
    ----------
    field : CellField
        Field whose snapped immersed Dirichlet cells are imposed.

    Returns
    -------
    CellField
        ``field`` with those cell values replaced.
    """
    boundary = field.boundary
    if (
        boundary is None
        or boundary.values is None
        or boundary.values.fixed_cells.numel() == 0
    ):
        return field
    data = field.data.index_copy(
        0, boundary.values.fixed_cells, boundary.values.fixed_values
    )
    return replace(field, data=data)


def _nearest_fixed_cells(
    field: CellField,
    cells: list[Tensor],
    distances: list[Tensor],
    values: list[Tensor],
) -> tuple[Tensor, Tensor]:
    """One constraint per cell: closest face wins, then earlier index."""
    grid = field.grid
    if not cells:
        empty = torch.empty(0, dtype=torch.long, device=grid.device)
        return empty, field.data[:0]
    cell_ids = torch.cat(cells)
    face_distances = torch.cat(distances)
    face_values = torch.cat(values)
    nearest = torch.full(
        (grid.num_cells,),
        torch.inf,
        dtype=face_distances.dtype,
        device=grid.device,
    ).scatter_reduce(0, cell_ids, face_distances, reduce="amin")
    order = torch.arange(cell_ids.numel(), device=grid.device)
    at_nearest = face_distances == nearest[cell_ids]
    candidate = torch.where(at_nearest, order, cell_ids.numel())
    chosen = torch.full(
        (grid.num_cells,),
        cell_ids.numel(),
        dtype=torch.long,
        device=grid.device,
    ).scatter_reduce(0, cell_ids, candidate, reduce="amin")
    unique_cells = torch.nonzero(chosen < cell_ids.numel(), as_tuple=True)[0]
    return unique_cells, face_values[chosen[unique_cells]]


# ---------------------------------------------------------------------------
# Face-field seeds
# ---------------------------------------------------------------------------


def _extrapolated_faces(field: CellField) -> FaceField:
    """Boundary faces hold the owner cell value; internal faces are zero."""
    grid = field.grid
    faces = FaceField.zeros(
        grid,
        dimension=field.dimension,
        component_shape=field.component_shape,
        name=field.name,
    )
    for kind, side in grid.boundary_keys:
        faces = faces.with_boundary_side(
            kind, side, field.data[grid.boundary_cells(kind, side)]
        )
    return faces


def _filled_boundary_faces(
    field: CellField, value: float, dimension: PhlowerDimensionTensor
) -> FaceField:
    """Constant ``value`` on every boundary face; zeros on internal faces."""
    grid = field.grid
    shape = field.component_shape
    dtype, device = field.data.dtype, field.data.device

    def filled(n_faces: int) -> Float[Tensor, " Fb *s"]:
        return torch.full((n_faces, *shape), value, dtype=dtype, device=device)

    return FaceField(
        grid,
        torch.zeros(
            (grid.internal.num_single_faces, *shape),
            dtype=dtype,
            device=device,
        ),
        filled(grid.boundary_side_size(BoundaryKind.DOMAIN)),
        filled(grid.boundary_side_size(BoundaryKind.IMMERSED)),
        filled(grid.boundary_side_size(BoundaryKind.IMMERSED)),
        dimension,
        field.name,
    )


def correct_inlet_outlet(field: CellField, phi: FaceField) -> CellField:
    """Correct local and flux-dependent conditions using ``phi``.

    Parameters
    ----------
    field : CellField
        Field whose local and flux-dependent conditions are corrected.
    phi : FaceField
        Face flux used by inlet and outlet conditions.

    Returns
    -------
    CellField
        ``field`` after the boundary correction.
    """
    return correct_coupled_boundary(field, BoundaryInputs(phi=phi))
