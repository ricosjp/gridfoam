"""Face fluxes shared by the boundary-condition tests."""

from __future__ import annotations

import torch

from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.utils.dimensions import dimVolumetricFlux


def outlet_flux(grid: AxisProjectedGrid, outlet: list[float]) -> FaceField:
    """Zero flux except ``outlet`` on the x+ faces.

    Parameters
    ----------
    grid : AxisProjectedGrid
        Mesh whose x+ patch receives the flux.
    outlet : list of float
        Flux of each x+ face; positive leaves the domain.

    Returns
    -------
    FaceField
        Volumetric flux, zero on every other face.
    """
    phi = FaceField.zeros(grid, dimVolumetricFlux)
    patch = grid.patches[DomainBoundaryPatch.X_PLUS][0]
    domain = phi.domain.clone()
    domain[patch.idx] = torch.tensor(
        outlet, dtype=grid.dtype, device=grid.device
    )
    return phi.with_boundary_side(patch.kind, patch.side, domain)
