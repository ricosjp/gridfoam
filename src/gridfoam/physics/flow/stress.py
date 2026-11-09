"""Explicit momentum stresses.

The momentum equation writes -div(nuEff*dev2(T(grad(U)))) on the left.
The positive divergence operator therefore stores -V*div(stress) as its
source; subtracting it exposes the physical sign in momentum_matrix.
A bound Reynolds stress retains its positive V*div(R) source convention.
"""

from __future__ import annotations

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.boundary.conditions.basic import ZeroGradientBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.meta.field_names import (
    REYNOLDS_STRESS,
    VELOCITY,
    viscous_stress_name,
)
from gridfoam.utils.broadcast import broadcast_to
from gridfoam.utils.dimensions import dimKinematicPressure


def viscous_stress_divergence(
    velocity: CellField, nu_eff: CellField | float, scheme: IDiscretization
) -> FvMatrix:
    """Positive ``div(nuEff * dev2(T(grad(U))))`` on the equation's left.

    An explicit left-hand term contributes its *negative* volume integral
    to the matrix source. The momentum equation subtracts this operator,
    exposing the physical minus sign at the equation definition.

    Parameters
    ----------
    velocity : CellField
        Velocity whose gradient forms the viscous stress.
    nu_eff : CellField or float
        Effective viscosity multiplying that stress, scalar when it is
        a field.
    scheme : IDiscretization
        Gradient and divergence schemes used to form the stress.

    Returns
    -------
    FvMatrix
        Explicit matrix whose source is ``-V`` times the divergence.

    Raises
    ------
    ValueError
        ``nu_eff`` is a non-scalar field.
    """
    gradient = scheme.fvc.grad(velocity)
    stress = _dev2_transpose(gradient)
    if isinstance(nu_eff, CellField):
        if nu_eff.component_shape != ():
            raise ValueError("nuEff must be a scalar field")
        stress = nu_eff.data.reshape(-1, 1, 1) * stress
    else:
        stress = stress * nu_eff
    explicit = _explicit_divergence(velocity, stress, scheme)
    volume = broadcast_to(velocity.grid.cell_volumes, explicit)
    return FvMatrix.zeros(velocity.grid, (3,)).add_source(-volume * explicit)


def reynolds_divergence(
    velocity: CellField,
    stress: Float[Tensor, " C 3 3"],
    scheme: IDiscretization,
) -> FvMatrix:
    """Explicit ``fvc::div(R)`` as a momentum source.

    Parameters
    ----------
    velocity : CellField
        Velocity whose mesh owns ``stress``.
    stress : Tensor
        Symmetric cell tensor, shape ``(cells, 3, 3)``.
    scheme : IDiscretization
        ``div`` scheme of the temporary field named ``R``.

    Returns
    -------
    FvMatrix
        Source ``V * div(R)`` and a zero left-hand side.
    """
    if stress.shape != (velocity.grid.num_cells, 3, 3):
        raise ValueError(
            "reynolds_stress must have shape "
            + f"({velocity.grid.num_cells}, 3, 3), got {tuple(stress.shape)}"
        )
    aligned = stress.to(dtype=velocity.data.dtype, device=velocity.data.device)
    patches = {patch: ZeroGradientBC() for patch in velocity.grid.patches}
    field = CellField.zeros(
        velocity.grid,
        dimension=dimKinematicPressure,
        component_shape=(3, 3),
        boundary_conditions=patches,
        name=REYNOLDS_STRESS,
    )
    divergence = scheme.fvc.div(correct_boundary(field.with_data(aligned)))
    volume = broadcast_to(velocity.grid.cell_volumes, divergence)
    return FvMatrix.zeros(velocity.grid, (3,)).add_source(volume * divergence)


def _dev2_transpose(
    gradient: Float[Tensor, " C 3 3"],
) -> Float[Tensor, " C 3 3"]:
    """Transposed velocity gradient with twice its spherical part removed.

    Forms ``T(grad) - (2/3) tr(T(grad)) I``, the tensor that appears in
    ``div(nuEff * dev2(T(grad(U))))``.
    """
    transposed = gradient.transpose(-1, -2)
    trace = torch.diagonal(transposed, dim1=-2, dim2=-1).sum(dim=-1)
    eye = torch.eye(3, dtype=gradient.dtype, device=gradient.device)
    return transposed - (2.0 / 3.0) * trace[:, None, None] * eye


def _explicit_divergence(
    velocity: CellField,
    stress: Float[Tensor, " C 3 3"],
    scheme: IDiscretization,
) -> Float[Tensor, " C 3"]:
    """Explicit divergence of the viscous stress tensor.

    Evaluates ``div(stress)`` under the operator key
    ``(nuEff*dev2(T(grad(U))))``.
    """
    name = viscous_stress_name(velocity.name or VELOCITY)
    patches = {patch: ZeroGradientBC() for patch in velocity.grid.patches}
    field = CellField.zeros(
        velocity.grid,
        dimension=dimKinematicPressure,
        component_shape=(3, 3),
        boundary_conditions=patches,
        name=name,
    )
    return scheme.fvc.div(correct_boundary(field.with_data(stress)))
