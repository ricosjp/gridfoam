"""Stored boundary values are reused until ``with_data`` drops them."""

from __future__ import annotations

from collections.abc import Mapping
from typing import override

import torch
from tests.helpers.grids import make_grid

from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.flow import InletOutletBC
from gridfoam.boundary.conditions.types import Evaluation
from gridfoam.boundary.correct import (
    correct_boundary,
    evaluate_local_boundaries,
)
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid._patch_faces import PatchFaces
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.fv import grad, interpolate, sn_grad
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.meta.field_names import PHI, VELOCITY, field_name
from gridfoam.utils.dimensions import (
    PhlowerDimensionTensor,
    dimless,
    dimVelocity,
    dimVolumetricFlux,
)


class _CountingDirichlet(DirichletBC):
    """Dirichlet condition that counts ``evaluate`` calls."""

    def __init__(self, value: torch.Tensor) -> None:
        super().__init__(value)
        self.calls = 0

    @override
    def evaluate(self, field: CellField, patch: PatchFaces) -> Evaluation:
        """Count this call, then return the fixed value."""
        self.calls += 1
        return super().evaluate(field, patch)


def _conditions(
    grid: AxisProjectedGrid,
    specified: Mapping[PatchName, DirichletBC | InletOutletBC | ZeroGradientBC],
) -> dict[PatchName, DirichletBC | InletOutletBC | ZeroGradientBC | EmptyBC]:
    """Fill zero-area patches with ``EmptyBC``.

    Parameters
    ----------
    grid : AxisProjectedGrid
        Grid whose patches must all be present.
    specified : Mapping
        Conditions for the patches this test names.

    Returns
    -------
    dict
        One condition for every patch.
    """
    conditions: dict[
        PatchName,
        DirichletBC | InletOutletBC | ZeroGradientBC | EmptyBC,
    ] = {}
    for name, blocks in grid.patches.items():
        if all(block.Sf.abs().sum().item() == 0.0 for block in blocks):
            conditions[name] = specified.get(name, EmptyBC())
        else:
            conditions[name] = specified[name]
    return conditions


def _scalar(
    grid: AxisProjectedGrid,
    data: torch.Tensor,
    dimension: PhlowerDimensionTensor,
    patches: Mapping[PatchName, DirichletBC | ZeroGradientBC],
    name: str,
) -> CellField:
    """Corrected scalar field with ``data`` copied into the cells."""
    field = CellField(
        grid,
        data,
        dimension,
        name=field_name(name),
        boundary=None,
    )
    return correct_boundary(
        field.with_boundary_conditions(_conditions(grid, patches))
    )


def test_boundary_state_is_evaluated_once_per_correction() -> None:
    """Operators read the stored boundary and do not evaluate it again."""
    grid = make_grid(resolution=(4, 2, 1))
    counted = _CountingDirichlet(torch.tensor(2.0, dtype=grid.dtype))
    wall = ZeroGradientBC()
    field = _scalar(
        grid,
        grid.cell_centers[:, 0].clone(),
        dimless,
        {
            DomainBoundaryPatch.X_MINUS: counted,
            DomainBoundaryPatch.X_PLUS: wall,
            DomainBoundaryPatch.Y_MINUS: wall,
            DomainBoundaryPatch.Y_PLUS: wall,
        },
        "psi_cache",
    )
    assert counted.calls == 1

    interpolate(field)
    grad(field)
    sn_grad(field)
    assert counted.calls == 1
    patch = grid.patches[DomainBoundaryPatch.X_MINUS][0]
    face = field.boundary
    assert face is not None and face.values is not None
    torch.testing.assert_close(
        face.values.psi.domain[patch.idx],
        torch.full_like(face.values.psi.domain[patch.idx], 2.0),
    )


def test_with_data_drops_the_stored_boundary() -> None:
    """``with_data`` clears the evaluation so the next correction reruns."""
    grid = make_grid(resolution=(4, 2, 1))
    counted = _CountingDirichlet(torch.tensor(2.0, dtype=grid.dtype))
    wall = ZeroGradientBC()
    field = _scalar(
        grid,
        grid.cell_centers[:, 0].clone(),
        dimless,
        {
            DomainBoundaryPatch.X_MINUS: counted,
            DomainBoundaryPatch.X_PLUS: wall,
            DomainBoundaryPatch.Y_MINUS: wall,
            DomainBoundaryPatch.Y_PLUS: wall,
        },
        "psi_cache_inval",
    )
    assert counted.calls == 1

    replaced = field.with_data(field.data * 2.0)
    assert replaced.boundary is not None
    assert replaced.boundary.values is None
    replaced = correct_boundary(replaced)
    assert counted.calls == 2

    # An in-place write does not drop the stored evaluation.
    replaced.data[:] = 1.0
    interpolate(replaced)
    assert counted.calls == 2


def test_inlet_outlet_follows_the_flux_passed_to_evaluate() -> None:
    """Outflow copies the cell; inflow uses the prescribed inlet value."""
    grid = make_grid(resolution=(4, 2, 1))
    inlet = torch.zeros(3, dtype=grid.dtype, device=grid.device)
    cell = torch.tensor(
        [1.0, 0.0, 0.0],
        dtype=grid.dtype,
        device=grid.device,
    )
    outlet = InletOutletBC(inlet)
    wall = ZeroGradientBC()
    velocity = CellField.uniform(
        grid,
        cell,
        dimVelocity,
        boundary_conditions=_conditions(
            grid,
            {
                DomainBoundaryPatch.X_MINUS: wall,
                DomainBoundaryPatch.X_PLUS: outlet,
                DomainBoundaryPatch.Y_MINUS: wall,
                DomainBoundaryPatch.Y_PLUS: wall,
            },
        ),
        name=VELOCITY,
    )
    patch = grid.patches[DomainBoundaryPatch.X_PLUS][0]
    phi = FaceField.zeros(grid, dimVolumetricFlux, name=PHI)

    def corrected(face_flux: float) -> torch.Tensor:
        phi.domain[patch.idx] = face_flux
        evaluations = evaluate_local_boundaries(velocity)
        evaluations[patch.name, patch.kind, patch.side] = outlet.evaluate(
            velocity,
            patch,
            phi=phi,
        )
        field = correct_boundary(velocity, evaluations)
        boundary = field.boundary
        assert boundary is not None and boundary.values is not None
        return boundary.values.psi.domain[patch.idx]

    outflow = corrected(1.0)
    torch.testing.assert_close(outflow, cell.expand_as(outflow))
    inflow = corrected(-1.0)
    torch.testing.assert_close(inflow, torch.zeros_like(inflow))
