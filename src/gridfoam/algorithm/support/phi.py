"""Make a boundary flux solvable, OpenFOAM ``adjustPhi``.

Incompressible SIMPLE, PISO, PIMPLE and potential flow all call this
before the pressure or potential equation.  When the pressure has no
fixed-value patch, outflow through patches that do not fix the velocity
is scaled so that the net boundary flux matches the fixed inflow.
``inletOutlet`` is adjustable even though its inflow value is prescribed.
A domain whose fixed inflow and fixed outflow already disagree, and
which has no adjustable outflow, is an error: the Poisson problem would
be singular.
"""

from __future__ import annotations

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.boundary.conditions.flow import InletOutletBC
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.utils.safe import small_like, vsmall_like


def needs_reference(field: CellField) -> bool:
    """Whether a singular field needs a reference cell.

    True when no patch fixes the value.  An absent boundary counts as
    needing one (OpenFOAM ``GeometricField::needReference``).

    Parameters
    ----------
    field : CellField
        Field whose patch conditions are inspected.  Evaluated face
        values are not required.
    """
    boundary = field.boundary
    if boundary is None:
        return True
    return not any(
        condition.fixes_value for condition in boundary.patches.values()
    )


def reference_cell(
    field: CellField, cell: int | None, value: float | None, label: str
) -> tuple[int, float] | None:
    """``(cell, value)`` for ``setReference`` when the field needs a pin.

    Parameters
    ----------
    field : CellField
        Field whose patch conditions decide whether a pin is needed.
    cell : int or None
        Configured reference cell, such as ``pRefCell``.
    value : float or None
        Configured reference value, such as ``pRefValue``.
    label : str
        Field label in the setting names, such as ``p`` or ``Phi``.

    Returns
    -------
    tuple of int and float or None
        The reference, or None when a patch fixes the value.

    Raises
    ------
    ValueError
        The field needs a pin and the cell or value is missing, or the
        cell lies outside the grid.
    """
    if not needs_reference(field):
        return None
    if cell is None and value is None:
        raise ValueError(
            f"{label} has no fixed value; "
            + f"set {label}RefCell and {label}RefValue"
        )
    if cell is None or value is None:
        raise ValueError(f"{label}RefCell and {label}RefValue are set together")
    num_cells = field.grid.num_cells
    if not 0 <= cell < num_cells:
        raise ValueError(
            f"{label} reference cell {cell} is outside the grid "
            + f"0..{num_cells - 1}"
        )
    return cell, float(value)


def adjust_phi(
    phi: FaceField, velocity: CellField, pressure: CellField
) -> tuple[FaceField, bool]:
    """Scale adjustable outflow so the boundary flux can be balanced.

    Parameters
    ----------
    phi : FaceField
        Volumetric flux.  Boundary blocks are positive out of the cell.
    velocity : CellField
        Velocity whose patch conditions select fixed and adjustable faces.
    pressure : CellField
        Pressure.  The flux is unchanged when this field already has a
        fixed-value patch.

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
        The fixed inflow and fixed outflow disagree, and no adjustable
        outflow is large enough to absorb the difference.
    """
    if phi.component_shape != ():
        raise ValueError(
            "adjustPhi expects a scalar flux, "
            + f"got component shape {phi.component_shape}"
        )
    # A fixed pressure patch already sets the level, so the flux stays.
    if not needs_reference(pressure):
        return phi, False
    boundary = velocity.boundary
    if boundary is None:
        raise ValueError("adjustPhi needs the velocity boundary conditions")
    mass_in = phi.single.new_zeros(())
    fixed_out = phi.single.new_zeros(())
    adjustable_out = phi.single.new_zeros(())
    adjustable: list[PatchFaces] = []
    # Split every boundary flux into inflow, fixed outflow and
    # adjustable outflow.
    for name, blocks in velocity.grid.patches.items():
        if name not in boundary.patches:
            raise ValueError(
                f"velocity has no boundary condition for patch {name}"
            )
        condition = boundary.patches[name]
        fixes = condition.fixes_value and not isinstance(
            condition, InletOutletBC
        )
        for patch in blocks:
            face_flux = _patch_flux(phi, patch)
            if face_flux.numel() == 0:
                continue
            inflow = face_flux < 0
            zeros = torch.zeros_like(face_flux)
            # The sign selects inflow or outflow. Values on the selected
            # side stay in the graph; the comparison itself does not.
            mass_in = mass_in - torch.where(inflow, face_flux, zeros).sum()
            outflow = torch.where(inflow, zeros, face_flux).sum()
            if fixes:
                fixed_out = fixed_out + outflow
            else:
                adjustable_out = adjustable_out + outflow
                adjustable.append(patch)
    total = vsmall_like(phi.single) + _absolute_sum(phi)
    # (inflow - fixed outflow) / adjustable outflow, or 1 if balanced.
    correction = _mass_correction(mass_in, fixed_out, adjustable_out, total)
    updated = phi
    # Positive faces only: inflow on an adjustable patch is left alone.
    for patch in adjustable:
        updated = _scale_outflow(updated, patch, correction)
    closed = _domain_is_closed(mass_in, fixed_out, adjustable_out, total)
    return updated, closed


def _mass_correction(
    mass_in: Float[Tensor, ""],
    fixed_out: Float[Tensor, ""],
    adjustable_out: Float[Tensor, ""],
    total: Float[Tensor, ""],
) -> Float[Tensor, ""]:
    """Scalar mass-correction factor that balances adjustable outflow.

    The decision to scale uses detached magnitudes, matching the
    OpenFOAM threshold. The factor itself is
    ``(mass_in - fixed_out) / adjustable_out`` and keeps the graph of
    those sums. When the adjustable outflow is below the threshold the
    factor is the constant ``1``, because no face flux is changed.
    """
    small = _python_float(small_like(total))
    tiny = _python_float(vsmall_like(total))
    adjustable_mag = abs(_python_float(adjustable_out))
    total_value = _python_float(total)
    if adjustable_mag > tiny and adjustable_mag / total_value > small:
        return (mass_in - fixed_out) / adjustable_out
    imbalance = abs(_python_float(fixed_out - mass_in)) / total_value
    if imbalance > 1.0e-8:
        raise ValueError(
            "continuity error cannot be removed by adjusting the outflow; "
            + f"total flux {total_value}, "
            + f"specified mass inflow {_python_float(mass_in)}, "
            + f"specified mass outflow {_python_float(fixed_out)}, "
            + f"adjustable mass outflow {_python_float(adjustable_out)}"
        )
    return torch.ones((), dtype=total.dtype, device=total.device)


def _domain_is_closed(
    mass_in: Float[Tensor, ""],
    fixed_out: Float[Tensor, ""],
    adjustable_out: Float[Tensor, ""],
    total: Float[Tensor, ""],
) -> bool:
    """Whether every boundary mass flux is negligible beside the total.

    The flag is not part of the flux graph.
    """
    small = _python_float(small_like(total))
    total_value = _python_float(total)
    return (
        abs(_python_float(mass_in)) / total_value < small
        and abs(_python_float(fixed_out)) / total_value < small
        and abs(_python_float(adjustable_out)) / total_value < small
    )


def _python_float(value: Float[Tensor, ""]) -> float:
    """Threshold or message value, detached from the flux graph."""
    return float(value.detach().item())


def _patch_flux(phi: FaceField, patch: PatchFaces) -> Tensor:
    if patch.num_faces == 0:
        return phi.single.new_empty((0,))
    return phi.boundary_side(patch.kind, patch.side)[patch.idx]


def _scale_outflow(
    phi: FaceField, patch: PatchFaces, factor: Float[Tensor, ""]
) -> FaceField:
    """Multiply positive fluxes on ``patch`` by ``factor``."""
    block = phi.boundary_side(patch.kind, patch.side).clone()
    values = block[patch.idx]
    scaled = torch.where(values > 0, values * factor, values)
    block = block.index_copy(0, patch.idx, scaled)
    return phi.with_boundary_side(patch.kind, patch.side, block)


def _absolute_sum(phi: FaceField) -> Float[Tensor, ""]:
    """``sum(mag(phi))`` over every stored face."""
    total = phi.single.abs().sum()
    total = total + phi.domain.abs().sum()
    total = total + phi.immersed_owner.abs().sum()
    return total + phi.immersed_neighbour.abs().sum()
