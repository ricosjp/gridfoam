"""Construct configured cell fields and initialize flow boundaries."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor

from gridfoam.algorithm.support.pressure import constrain_pressure
from gridfoam.boundary.conditions.basic import DirichletBC, ZeroGradientBC
from gridfoam.boundary.conditions.factory import create_boundary_condition
from gridfoam.boundary.conditions.helpers import validate_boundary_shape
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.correct import (
    apply_fixed_cells,
    correct_boundary,
    correct_inlet_outlet,
)
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.operators.flux import flux
from gridfoam.meta.config.condition import ConditionConfig
from gridfoam.meta.config.patch_name import PatchName, expand_patch_names
from gridfoam.meta.field_names import PHI, VELOCITY, FieldName, field_name
from gridfoam.utils.dimensions import dimTime, dimVolumetricFlux


def create_fields(
    grid: IGrid,
    conditions: dict[str, ConditionConfig],
    *,
    dirichlet: Mapping[FieldName, Mapping[PatchName, Tensor]] | None = None,
) -> dict[FieldName, CellField]:
    """Expand patch selectors and build uniform fields without evaluating BCs.

    Every mesh patch must have exactly one condition. Coupled conditions are
    evaluated later, once their velocity, flux or thermal inputs exist.

    ``dirichlet`` replaces values on configured ``fixedValue`` patches,
    using exact patch names. Values have the field's component shape or
    ``(patch_faces, *component_shape)`` and retain their autograd history.
    The field's physical dimension also applies to its boundary values.
    Unknown fields/patches and changes to boundary types are rejected.

    Parameters
    ----------
    grid : IGrid
        Mesh the fields are built on.
    conditions : dict of str to ConditionConfig
        Uniform internal values and patch conditions for each field.
    dirichlet : mapping of FieldName to mapping of PatchName to Tensor, optional
        Replacement values for configured ``fixedValue`` patches.

    Returns
    -------
    dict of FieldName to CellField
        Uniform fields with patch conditions attached and not evaluated.

    Raises
    ------
    ValueError
        A patch condition is missing or repeated, or a Dirichlet
        override is unknown, not fixedValue, or nonfinite.
    """
    overrides = {} if dirichlet is None else dirichlet
    configured = {
        field_name(name): config for name, config in conditions.items()
    }
    unknown = overrides.keys() - configured.keys()
    if unknown:
        raise ValueError(f"unknown Dirichlet fields: {sorted(unknown)}")

    fields: dict[FieldName, CellField] = {}
    for label, config in configured.items():
        patches = _patch_conditions(grid, label, config)
        field = CellField.uniform(
            grid, config.internal, config.dimension, name=label
        )
        for patch, data in overrides.get(label, {}).items():
            patches[patch] = _bind_dirichlet(field, patches, patch, data)
        fields[label] = field.with_boundary_conditions(patches)
    return fields


def _patch_conditions(
    grid: IGrid, label: FieldName, config: ConditionConfig
) -> dict[PatchName, BoundaryCondition]:
    """Expand selectors into one condition for every grid patch."""
    patches: dict[PatchName, BoundaryCondition] = {}
    for boundary in config.boundary.values():
        condition = create_boundary_condition(boundary, grid.dtype, grid.device)
        for patch in expand_patch_names(boundary.patches, grid.patches):
            if patch in patches:
                raise ValueError(f"{label}: repeated boundary for {patch}")
            patches[patch] = condition
    # A patch without faces, such as the two sides of a periodic
    # axis, is never evaluated; it needs no condition from the case.
    for patch, sides in grid.patches.items():
        if patch not in patches and all(side.num_faces == 0 for side in sides):
            patches[patch] = ZeroGradientBC()
    missing = grid.patches.keys() - patches.keys()
    if missing:
        raise ValueError(
            f"{label}: missing boundary conditions for "
            + str(sorted(map(str, missing)))
        )
    return patches


def _bind_dirichlet(
    field: CellField,
    patches: Mapping[PatchName, BoundaryCondition],
    patch: PatchName,
    data: Tensor,
) -> DirichletBC:
    """Bind a differentiable value only where the case allows it."""
    label = field.name
    if patch not in patches:
        raise ValueError(f"{label}: unknown boundary patch {patch!r}")
    if not patches[patch].binds_value:
        raise ValueError(
            f"{label}: Dirichlet binding requires a fixedValue "
            f"boundary at {patch}"
        )
    if not data.is_floating_point() or not torch.isfinite(data).all():
        raise ValueError(
            f"{label}: boundary {patch} requires finite floating values"
        )
    for faces in field.grid.patches[patch]:
        validate_boundary_shape(data, field, faces, label)
    return DirichletBC(data)


type BoundaryOverrides = Mapping[
    FieldName, Mapping[PatchName, BoundaryCondition]
]
"""Patch conditions that replace configured ones, by field and patch."""


def override_boundaries(
    fields: Mapping[FieldName, CellField], overrides: BoundaryOverrides
) -> dict[FieldName, CellField]:
    """Replace named patch conditions of ``fields``.

    The overrides are applied again after every remesh, so a condition
    must not hold per-face data of one grid: a per-face ``DirichletBC``
    value is rejected when its face count does not match. A condition
    that computes its values from the patch, as a
    :class:`~gridfoam.boundary.conditions.interfaces.LocalBoundaryCondition`
    may, works on every grid.

    Parameters
    ----------
    fields : mapping of FieldName to CellField
        Fields whose other patches keep their conditions.
    overrides : BoundaryOverrides
        Replacement condition per field and patch.

    Returns
    -------
    dict of FieldName to CellField
        Fields with the replaced conditions, not evaluated.

    Raises
    ------
    ValueError
        ``overrides`` names a field or patch the fields do not have, or
        a ``DirichletBC`` value fits neither the component shape nor the
        patch's faces.
    """
    result = dict(fields)
    for name, patches in overrides.items():
        if name not in result:
            raise ValueError(f"boundary conditions name unknown field {name}")
        current = result[name].boundary
        known = {} if current is None else current.patches
        unknown = sorted(str(patch) for patch in set(patches) - set(known))
        if unknown:
            raise ValueError(f"{name}: unknown patches {unknown}")
        for patch, condition in patches.items():
            if isinstance(condition, DirichletBC):
                _require_grid_value(result[name], patch, condition.value)
        result[name] = result[name].with_boundary_conditions(
            {**known, **patches}
        )
    return result


def _require_grid_value(
    field: CellField, patch: PatchName, value: Tensor
) -> None:
    """Reject a fixed value whose per-face shape is from another grid."""
    for faces in field.grid.patches[patch]:
        try:
            validate_boundary_shape(
                value, field, faces, f"{field.name}.{patch}"
            )
        except ValueError as exc:
            exc.add_note(
                "a per-face value belongs to one grid; compute it from the "
                "patch in a LocalBoundaryCondition to keep it after remesh"
            )
            raise


def initialize_flow(
    fields: Mapping[FieldName, CellField], pressure_name: FieldName
) -> tuple[dict[FieldName, CellField], FaceField]:
    """Seed inlet/outlet conditions with zero flux, then form ``Sf & U``.

    Parameters
    ----------
    fields : mapping of FieldName to CellField
        Case fields with the starting velocity and pressure; not changed.
    pressure_name : FieldName
        Pressure field initialized from the flux.

    Returns
    -------
    dict of FieldName to CellField
        Copy of ``fields`` with the corrected velocity and initialized
        pressure.
    FaceField
        Volumetric flux formed from the corrected velocity.
    """
    velocity = fields[VELOCITY]
    seed = FaceField.filled(
        velocity.grid, dimVolumetricFlux, value=0.0, name=PHI
    )
    velocity = apply_fixed_cells(correct_inlet_outlet(velocity, seed))
    phi = flux(velocity).with_name(PHI)
    velocity = apply_fixed_cells(correct_inlet_outlet(velocity, phi))
    phi = flux(velocity).with_name(PHI)
    pressure = initial_pressure(fields[pressure_name], velocity, phi)
    return {**fields, VELOCITY: velocity, pressure_name: pressure}, phi


def initial_pressure(
    pressure: CellField, velocity: CellField, phi: FaceField
) -> CellField:
    """Evaluate pressure with zero flux mismatch before momentum exists.

    Parameters
    ----------
    pressure : CellField
        Pressure whose boundary is evaluated.
    velocity : CellField
        Velocity used by the pressure boundary constraint.
    phi : FaceField
        Flux treated as having no mismatch.

    Returns
    -------
    CellField
        Pressure with boundaries constrained at zero flux mismatch.
    """
    grid = pressure.grid
    reciprocal = correct_boundary(
        CellField.uniform(
            grid,
            1.0,
            dimTime,
            boundary_conditions={
                name: ZeroGradientBC() for name in grid.patches
            },
        )
    )
    return constrain_pressure(pressure, velocity, phi, reciprocal)
