"""Boussinesq buoyancy: density ratio, ``gh``, hydrostatic flux and source.

The expressions follow OpenFOAM 2412 ``buoyantBoussinesqSimpleFoam`` and
``buoyantBoussinesqPimpleFoam``.  ``rhok = 1 - beta*(T - TRef)``.
``gh = (g & C) - ghRef`` and ``ghf = (g & Cf) - ghRef``, with

``ghRef = (g & (cmptMag(g)/|g|))*hRef``

when ``|g| > SMALL`` and zero otherwise (``gh.H``).  The momentum body
force is ``fvc::reconstruct((-ghf*snGrad(rhok))*magSf)``.  The pressure
flux is ``phig = -rAUf*ghf*snGrad(rhok)*magSf``.  Absolute pressure is
``p = p_rgh + rhok*gh``.

The temperature equation is in
:mod:`gridfoam.physics.heat.temperature`.
"""

from __future__ import annotations

import torch
from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields import CellField, FaceField, require_boundary
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.reconstruct import reconstruct
from gridfoam.meta.config.property import BoussinesqConfig
from gridfoam.meta.enums import (
    BoundaryKind,
    FaceSide,
)
from gridfoam.meta.field_names import (
    GH,
    GHF,
    PRESSURE,
    RHOK,
    TEMPERATURE,
)
from gridfoam.physics.heat._fields import corrected_scalar
from gridfoam.utils.dimensions import (
    assert_compatible,
    dimless,
    dimSpecificEnergy,
    dimTemperature,
)
from gridfoam.utils.safe import small_like


def density_ratio(temperature: CellField, heat: BoussinesqConfig) -> CellField:
    """Boussinesq density ratio ``rhok = 1 - beta*(T - TRef)``.

    Evaluated on cells and boundary faces so ``snGrad(rhok)`` follows
    ``-beta*snGrad(T)``.

    Parameters
    ----------
    temperature : CellField
        Temperature ``T``.  Its boundary is corrected when it has not
        been evaluated yet.
    heat : BoussinesqConfig
        ``beta`` and ``TRef``.

    Returns
    -------
    CellField
        Dimensionless ``rhok`` with a calculated boundary, so
        ``snGrad(rhok)`` is ``-beta*snGrad(T)``.
    """
    assert_compatible(temperature.dimension, dimTemperature, TEMPERATURE)
    field = corrected_scalar(temperature, TEMPERATURE)
    beta = field.data.new_full((), heat.beta)
    reference = field.data.new_full((), heat.t_ref)
    data = 1.0 - beta * (field.data - reference)
    psi = (
        require_boundary(field)
        .psi.map(lambda block: 1.0 - beta * (block - reference))
        .with_dimension(dimless)
    )
    return CellField.zeros(
        field.grid, name=RHOK, dimension=dimless
    ).as_calculated(data, psi, dimless)


def absolute_pressure(
    pressure: CellField,
    temperature: CellField,
    heat: BoussinesqConfig,
) -> CellField:
    """Absolute kinematic pressure from ``p_rgh`` and buoyancy.

    Reconstructs ``p = p_rgh + rhok*gh`` on cells and faces.

    Parameters
    ----------
    pressure : CellField
        Solved kinematic pressure ``p_rgh``.
    temperature : CellField
        Temperature used for ``rhok``.
    heat : BoussinesqConfig
        Gravity, ``hRef``, ``beta`` and ``TRef``.

    Returns
    -------
    CellField
        Absolute kinematic pressure.  The cell dimension of ``pressure``
        is kept.  Face values use ``ghf``.
    """
    ratio = density_ratio(temperature, heat)
    potential = _gh_field(pressure.grid, heat)
    summed = pressure + ratio * potential
    return summed.with_name(PRESSURE)


def hydrostatic_flux(
    temperature: CellField,
    heat: BoussinesqConfig,
    scheme: IDiscretization,
) -> FaceField:
    """Hydrostatic buoyancy flux through each face.

    Forms ``-ghf * snGrad(rhok) * |Sf|``, the face contribution that
    enters the pressure / flux corrector.

    Parameters
    ----------
    temperature : CellField
        Temperature entering the momentum or pressure equation.
    heat : BoussinesqConfig
        Gravity and ``hRef``.
    scheme : IDiscretization
        ``snGrad(rhok)`` is read from ``snGradSchemes``.

    Returns
    -------
    FaceField
        Scalar flux.  Positive along ``Sf`` on internal faces and out of
        the adjacent cell on boundary faces, with dimension ``[L^3/T^2]``.
        Multiplication by ``rAUf`` gives a volumetric flux.
    """
    ratio = density_ratio(temperature, heat)
    gradient = scheme.fvc.sn_grad(ratio)
    weighted = _face_gh(temperature.grid, heat) * gradient
    return (weighted * FaceField.mag_Sf(temperature.grid)).map(torch.neg)


def pressure_flux(r_auf: FaceField, hydrostatic: FaceField) -> FaceField:
    """Buoyancy correction added to the predicted face flux.

    Scales the hydrostatic flux by the interpolated reciprocal momentum
    diagonal ``rAUf``.

    Parameters
    ----------
    r_auf : FaceField
        Interpolated reciprocal momentum diagonal.
    hydrostatic : FaceField
        ``-ghf*snGrad(rhok)*magSf``.

    Returns
    -------
    FaceField
        Buoyancy contribution added to ``phiHbyA``.
    """
    return r_auf * hydrostatic


def buoyancy_source(
    temperature: CellField,
    heat: BoussinesqConfig,
    scheme: IDiscretization,
) -> Float[Tensor, "C 3"]:
    """Cell buoyancy force reconstructed from the hydrostatic face flux.

    Reconstructs ``(-ghf * snGrad(rhok) * |Sf|)`` into a cell vector
    (OpenFOAM ``fvc::reconstruct``).

    Parameters
    ----------
    temperature : CellField
        Temperature used for ``rhok``.
    heat : BoussinesqConfig
        Gravity and ``hRef``.
    scheme : IDiscretization
        Surface-normal gradient scheme for ``rhok``.

    Returns
    -------
    Tensor
        Cell vector.  The momentum equation multiplies it by the cell
        volume, as ``fvVectorMatrix == reconstruct(...)`` does.
        A bound weight scales that source outside this function.
    """
    return reconstruct(hydrostatic_flux(temperature, heat, scheme))


def _gh_field(grid: IGrid, heat: BoussinesqConfig) -> CellField:
    """Gravitational potential ``g·x - g·hRef`` on cells and faces."""
    return CellField.zeros(
        grid, dimension=dimSpecificEnergy, name=GH
    ).as_calculated(
        _cell_gh(grid, heat),
        _face_gh(grid, heat),
        dimSpecificEnergy,
    )


def _cell_gh(grid: IGrid, heat: BoussinesqConfig) -> Float[Tensor, " C"]:
    gravity = grid.cell_centers.new_tensor(heat.g)
    reference = _gh_reference(gravity, gravity.new_full((), heat.h_ref))
    return grid.cell_centers @ gravity - reference


def _face_gh(grid: IGrid, heat: BoussinesqConfig) -> FaceField:
    """Potential at internal faces and each side's actual boundary point."""
    gravity = grid.cell_centers.new_tensor(heat.g)
    reference = _gh_reference(gravity, gravity.new_full((), heat.h_ref))
    internal = grid.internal
    single = grid.face_centers[internal.single_idx] @ gravity - reference
    domain = (
        grid.boundary_centers(BoundaryKind.DOMAIN, FaceSide.OWNER) @ gravity
        - reference
    )
    immersed = []
    for side in (FaceSide.OWNER, FaceSide.NEIGHBOUR):
        # The two cuts can lie at different heights (e.g. a thin solid).
        # Neither generally coincides with the background face center.
        points = grid.boundary_centers(BoundaryKind.IMMERSED, side)
        immersed.append(points @ gravity - reference)
    return FaceField(
        grid,
        single,
        domain,
        immersed[0],
        immersed[1],
        dimension=dimSpecificEnergy,
        name=GHF,
    )


def _gh_reference(
    gravity: Float[Tensor, " 3"], h_ref: Float[Tensor, ""]
) -> Float[Tensor, ""]:
    """Hydrostatic reference offset from ``hRef``.

    Projects gravity onto ``abs(g)/|g|`` and multiplies by ``hRef``.
    Returns zero when ``|g|`` is negligible.
    """
    magnitude = torch.linalg.vector_norm(gravity)
    if magnitude <= small_like(magnitude):
        return gravity.new_zeros(())
    direction = gravity.abs() / magnitude
    return torch.dot(gravity, direction) * h_ref
