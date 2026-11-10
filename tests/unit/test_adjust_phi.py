"""Outflow scaling balances the boundary flux or reports a fixed imbalance."""

from __future__ import annotations

from collections.abc import Mapping

import pytest
import torch
from tests.helpers.grids import make_grid

from gridfoam.algorithm.support.phi import adjust_phi
from gridfoam.boundary.conditions.basic import (
    DirichletBC,
    EmptyBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.flow import InletOutletBC
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.meta.field_names import PHI, PRESSURE, VELOCITY
from gridfoam.utils.dimensions import (
    dimKinematicPressure,
    dimVelocity,
    dimVolumetricFlux,
)


def _conditions(
    grid: AxisProjectedGrid,
    specified: Mapping[PatchName, DirichletBC | InletOutletBC | ZeroGradientBC],
) -> dict[PatchName, DirichletBC | InletOutletBC | ZeroGradientBC | EmptyBC]:
    """Fill zero-area patches with ``EmptyBC`` and keep ``specified``.

    Parameters
    ----------
    grid : AxisProjectedGrid
        Grid whose patches must all be present.
    specified : Mapping
        Conditions for the patches this test names.

    Returns
    -------
    dict
        One condition for every patch. A zero-area patch omitted from
        ``specified`` receives ``EmptyBC``.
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


def _flux(grid: AxisProjectedGrid) -> FaceField:
    """Scalar volumetric flux, initially zero."""
    return FaceField.zeros(grid, dimVolumetricFlux, name=PHI)


def _set_domain_flux(
    phi: FaceField,
    patch: DomainBoundaryPatch,
    value: float,
) -> None:
    """Write ``value`` onto one domain patch of ``phi``."""
    for block in phi.grid.patches[patch]:
        phi.domain[block.idx] = value


def _velocity(
    grid: AxisProjectedGrid,
    outlet: DirichletBC | InletOutletBC,
) -> CellField:
    """Unit inlet velocity and ``outlet`` on the downstream patch."""
    inlet = torch.tensor(
        [1.0, 0.0, 0.0],
        dtype=grid.dtype,
        device=grid.device,
    )
    conditions = _conditions(
        grid,
        {
            DomainBoundaryPatch.X_MINUS: DirichletBC(inlet),
            DomainBoundaryPatch.X_PLUS: outlet,
            DomainBoundaryPatch.Y_MINUS: ZeroGradientBC(),
            DomainBoundaryPatch.Y_PLUS: ZeroGradientBC(),
        },
    )
    return CellField.zeros(
        grid,
        dimVelocity,
        (3,),
        boundary_conditions=conditions,
        name=VELOCITY,
    )


def _pressure(grid: AxisProjectedGrid, *, fixed: bool) -> CellField:
    """Pressure with or without one fixed-value patch."""
    inlet = DirichletBC(torch.zeros((), dtype=grid.dtype, device=grid.device))
    wall = ZeroGradientBC()
    specified: dict[PatchName, DirichletBC | ZeroGradientBC] = {
        DomainBoundaryPatch.X_MINUS: inlet if fixed else wall,
        DomainBoundaryPatch.X_PLUS: wall,
        DomainBoundaryPatch.Y_MINUS: wall,
        DomainBoundaryPatch.Y_PLUS: wall,
    }
    return CellField.zeros(
        grid,
        dimKinematicPressure,
        boundary_conditions=_conditions(grid, specified),
        name=PRESSURE,
    )


def test_adjust_phi_balances_domain_flux() -> None:
    """An inletOutlet patch absorbs the inlet/outlet imbalance."""
    grid = make_grid(resolution=(4, 2, 1))
    velocity = _velocity(
        grid,
        InletOutletBC(torch.zeros(3, dtype=grid.dtype, device=grid.device)),
    )
    pressure = _pressure(grid, fixed=False)
    phi = _flux(grid)
    _set_domain_flux(phi, DomainBoundaryPatch.X_MINUS, -1.0)
    _set_domain_flux(phi, DomainBoundaryPatch.X_PLUS, 0.8)
    single = phi.single.clone()

    updated, closed = adjust_phi(phi, velocity, pressure)

    assert abs(updated.domain.sum().item()) < 1e-10
    assert torch.equal(updated.single, single)
    assert closed is False


def test_adjust_phi_rejects_an_unbalanced_fixed_outflow() -> None:
    """A fixed imbalance with no adjustable outflow is an error.

    The original flux tensor is left unchanged.
    """
    grid = make_grid(resolution=(4, 2, 1))
    outlet = torch.zeros(3, dtype=grid.dtype, device=grid.device)
    velocity = _velocity(grid, DirichletBC(outlet))
    pressure = _pressure(grid, fixed=False)
    phi = _flux(grid)
    _set_domain_flux(phi, DomainBoundaryPatch.X_MINUS, -1.0)
    _set_domain_flux(phi, DomainBoundaryPatch.X_PLUS, 0.5)
    before = phi.domain.clone()

    with pytest.raises(ValueError, match="continuity error"):
        adjust_phi(phi, velocity, pressure)
    assert torch.equal(phi.domain, before)


def test_adjust_phi_leaves_a_balanced_fixed_outflow() -> None:
    """Fixed inflow and outflow that already match are not scaled."""
    grid = make_grid(resolution=(4, 2, 1))
    outlet = torch.zeros(3, dtype=grid.dtype, device=grid.device)
    velocity = _velocity(grid, DirichletBC(outlet))
    pressure = _pressure(grid, fixed=False)
    phi = _flux(grid)
    _set_domain_flux(phi, DomainBoundaryPatch.X_MINUS, -1.0)
    _set_domain_flux(phi, DomainBoundaryPatch.X_PLUS, 1.0)
    before = phi.domain.clone()

    updated, _closed = adjust_phi(phi, velocity, pressure)
    assert torch.equal(updated.domain, before)


def test_adjust_phi_skips_scaling_when_pressure_is_fixed() -> None:
    """A fixed pressure patch leaves the flux object unchanged."""
    grid = make_grid(resolution=(4, 2, 1))
    velocity = _velocity(
        grid,
        InletOutletBC(torch.zeros(3, dtype=grid.dtype, device=grid.device)),
    )
    pressure = _pressure(grid, fixed=True)
    phi = _flux(grid)
    _set_domain_flux(phi, DomainBoundaryPatch.X_PLUS, 0.8)

    updated, closed = adjust_phi(phi, velocity, pressure)
    assert updated is phi
    assert closed is False
