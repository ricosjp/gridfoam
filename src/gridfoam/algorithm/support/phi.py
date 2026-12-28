"""Balance boundary fluxes in each region requiring a pressure reference.

Only positive outflow on adjustable patches can absorb a mismatch.
The pressure and potential solvers use their own boundary conditions to
identify which regions need this correction.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.algorithm.support.regions import (
    PressureRegions,
    continuity_tolerance,
)
from gridfoam.boundary.conditions.flow import InletOutletBC
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.utils.safe import small_like, vsmall_like


def adjust_phi(
    phi: FaceField, velocity: CellField, regions: PressureRegions
) -> tuple[FaceField, bool]:
    """Scale adjustable outflow so the boundary flux can be balanced.

    Parameters
    ----------
    phi : FaceField
        Volumetric flux.  Boundary blocks are positive out of the cell.
    velocity : CellField
        Velocity whose patch conditions select fixed and adjustable faces.
    regions : PressureRegions
        Pressure constraints of this pass. Fixed regions keep their flux.

    Returns
    -------
    phi : FaceField
        Flux with positive adjustable boundary values multiplied by the
        OpenFOAM mass correction.  Internal faces are unchanged.
    closed : bool
        True when every boundary mass flux is negligible beside the
        total flux, which is the OpenFOAM return value.

    Raises
    ------
    ValueError
        The flux balance is non-finite, or fixed inflow and outflow
        disagree and no adjustable outflow can absorb the difference.
    """
    if phi.component_shape != ():
        raise ValueError(
            "adjustPhi expects a scalar flux, "
            + f"got component shape {phi.component_shape}"
        )
    if phi.grid is not regions.grid or velocity.grid is not regions.grid:
        raise ValueError(
            "adjustPhi requires flux, velocity and pressure on one grid"
        )
    if not regions.needs_reference:
        return phi, False
    balance = _FluxBalance.collect(phi, velocity)
    factor, closed = balance.correction(regions)
    return balance.apply(phi, factor), closed


@dataclass(frozen=True, eq=False)
class _FluxBalance:
    """Oriented boundary totals and the patches that can absorb a mismatch."""

    mass_in: Float[Tensor, " R"]
    fixed_out: Float[Tensor, " R"]
    adjustable_out: Float[Tensor, " R"]
    total: Float[Tensor, " R"]
    adjustable: tuple[PatchFaces, ...]

    @classmethod
    def collect(cls, phi: FaceField, velocity: CellField) -> _FluxBalance:
        components = velocity.grid.components
        boundary = velocity.boundary
        if boundary is None:
            raise ValueError("adjustPhi needs the velocity boundary conditions")
        labels = components.labels
        # Sum and scale boundary fluxes in double precision. Rounding each
        # subtotal in float32 can leave a source after balancing one cell.
        mass_in = phi.single.new_zeros(
            components.first.shape, dtype=torch.float64
        )
        fixed_out = torch.zeros_like(mass_in)
        adjustable_out = torch.zeros_like(mass_in)
        # The tolerances still follow the precision of the stored flux.
        total = phi.single.new_zeros(components.first.shape).index_add(
            0, labels[velocity.grid.internal.owner_s], phi.single.detach().abs()
        )
        adjustable: list[PatchFaces] = []
        # Split every boundary flux into inflow, fixed outflow and
        # adjustable outflow.
        for name, blocks in velocity.grid.patches.items():
            if name not in boundary.patches:
                raise ValueError(
                    f"velocity has no boundary condition for patch {name}"
                )
            condition = boundary.patches[name]
            # adjustPhi makes an exception for inletOutlet. Its positive
            # fluxes can be scaled despite its static mixed classification.
            can_adjust = not condition.fixes_value or isinstance(
                condition, InletOutletBC
            )
            for patch in blocks:
                face_flux = phi.on_patch(patch)
                region = labels[patch.adj_cells]
                total = total.index_add(0, region, face_flux.detach().abs())
                face_flux = face_flux.double()
                inflow = face_flux < 0
                zeros = torch.zeros_like(face_flux)
                # The sign selects inflow or outflow. Values on the selected
                # side stay in the graph; the comparison itself does not.
                mass_in = mass_in.index_add(
                    0, region, torch.where(inflow, -face_flux, zeros)
                )
                outflow = torch.where(inflow, zeros, face_flux)
                if can_adjust:
                    adjustable_out = adjustable_out.index_add(
                        0, region, outflow
                    )
                    adjustable.append(patch)
                else:
                    fixed_out = fixed_out.index_add(0, region, outflow)

        return cls(mass_in, fixed_out, adjustable_out, total, tuple(adjustable))

    def correction(
        self, regions: PressureRegions
    ) -> tuple[Float[Tensor, " R"], bool]:
        missing = regions.unanchored
        tiny = vsmall_like(self.total)
        small = small_like(self.total)
        total = self.total + tiny
        can_scale = (self.adjustable_out > tiny) & (
            self.adjustable_out / total > small
        )
        imbalance = (self.mass_in - self.fixed_out).abs()
        limit = continuity_tolerance(
            self.total, regions.absolute_flux_tolerance
        )
        invalid = ~torch.isfinite(limit)
        failed = invalid | (missing & ~can_scale & (imbalance > limit))
        if failed.any():
            if invalid.any():
                raise ValueError(
                    "non-finite flux or continuity tolerance in adjustPhi"
                )
            index = int(failed.nonzero()[0, 0])
            incoming = float(self.mass_in[index].detach())
            fixed = float(self.fixed_out[index].detach())
            adjustable = float(self.adjustable_out[index].detach())
            raise ValueError(
                f"continuity error in component {index}: "
                f"cannot adjust outflow with specified mass inflow {incoming}, "
                f"specified mass outflow {fixed}, "
                f"adjustable mass outflow {adjustable}"
            )

        # Mask the denominator before division: inactive components may have
        # no adjustable faces and must not introduce NaNs into the backward.
        scale = missing & can_scale
        denominator = torch.where(scale, self.adjustable_out, 1.0)
        factor = torch.where(
            scale, (self.mass_in - self.fixed_out) / denominator, 1.0
        )
        closed = (
            missing
            & (self.mass_in / total < small)
            & (self.fixed_out / total < small)
        )
        return factor, bool(
            (closed & (self.adjustable_out / total < small)).all()
        )

    def apply(self, phi: FaceField, factor: Float[Tensor, " R"]) -> FaceField:
        labels = phi.grid.components.labels
        updated = phi
        for patch in self.adjustable:
            updated = _scale_outflow(
                updated, patch, factor[labels[patch.adj_cells]]
            )
        return updated


def _scale_outflow(
    phi: FaceField, patch: PatchFaces, factor: Float[Tensor, " Fp"]
) -> FaceField:
    """Multiply positive fluxes by the factor of their adjacent cell."""
    block = phi.boundary_side(patch.kind, patch.side).clone()
    values = block[patch.idx]
    scaled = torch.where(values > 0, (values * factor).to(values.dtype), values)
    block = block.index_copy(0, patch.idx, scaled)
    return phi.with_boundary_side(patch.kind, patch.side, block)
