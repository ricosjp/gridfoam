"""Wall turbulence boundary conditions.

``nutkWallFunction`` follows OpenFOAM: ``nut`` is zero at or below
``y+_lam`` and the log law above it. ``epsilonWallFunction`` averages
the sublayer and log-layer dissipation over the wall cell, which is not
OpenFOAM's ``epsilonWallFunction``. Both read only the adjacent cell and
the face axis, so thin bodies and narrow gaps need no neighbour, and the
values stay finite as ``y`` tends to zero or the axis grazes the wall.
Domain walls use the same formulas with an axis cosine of one.

``nutUSpaldingWallFunction`` follows OpenFOAM's ``calcUTau``.
``alphatWallFunction`` is the incompressible Jayatilleke thermal wall
function. ``kqRWallFunction`` is a named ``zeroGradient`` condition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, override

import torch
from torch import Tensor

from gridfoam.boundary.conditions._wall_law import (
    layer_integrals,
    sublayer_thickness,
    y_plus_lam,
    y_plus_laminar,
)
from gridfoam.boundary.conditions.helpers import (
    patch_fraction,
    patch_zero,
)
from gridfoam.boundary.conditions.types import (
    BoundaryInputs,
    CoupledBoundaryCondition,
    Evaluation,
    LocalBoundaryCondition,
)
from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid._patch_faces import PatchFaces
from gridfoam.meta.enums import BoundaryConditionType
from gridfoam.utils.safe import rootvsmall_like, small_like


@dataclass(frozen=True)
class KqRWallFunctionBC(LocalBoundaryCondition):
    """Wall treatment for ``k`` / ``q`` / ``R``: zero normal gradient.

    OpenFOAM name: ``kqRWallFunction``.
    """

    type: ClassVar[BoundaryConditionType] = (
        BoundaryConditionType.KQR_WALL_FUNCTION
    )
    marks_wall: ClassVar[bool] = True

    def evaluate(self, field: CellField, patch: PatchFaces) -> Evaluation:
        """Return zero-gradient coefficients.

        Parameters
        ----------
        field : CellField
            Scalar wall field being corrected.
        patch : PatchFaces
            Wall side to evaluate.

        Returns
        -------
        Evaluation
            Zero value fraction and zero references.

        Raises
        ------
        ValueError
            ``field`` is not scalar.
        """
        _validate_scalar(field)
        return (
            patch_fraction(field, patch, 0.0),
            patch_zero(field, patch),
            patch_zero(field, patch),
        )


@dataclass(frozen=True)
class NutKWallFunctionBC(CoupledBoundaryCondition):
    """Eddy viscosity on a wall from the log law and near-wall ``k``.

    With ``u_k = Cmu^(1/4) sqrt(k)`` and ``y+ = u_k y / nu``, OpenFOAM
    ``nutkWallFunction::nut`` sets ``nut = 0`` for ``y+ <= y+_lam`` and
    ``nut = nu (kappa y+ / ln(E y+) - 1)`` above it. ``y`` is the
    wall-normal distance of the adjacent cell centre.

    YAML name: ``nutkWallFunction``.
    """

    Cmu: float = 0.09
    kappa: float = 0.41
    E: float = 9.8
    type: ClassVar[BoundaryConditionType] = (
        BoundaryConditionType.NUT_K_WALL_FUNCTION
    )
    marks_wall: ClassVar[bool] = True
    fixes_value: ClassVar[bool] = True
    assignable: ClassVar[bool] = False

    @override
    def evaluate_with(
        self, field: CellField, patch: PatchFaces, inputs: BoundaryInputs
    ) -> Evaluation:
        """Evaluate from the shared coupling inputs; see :meth:`evaluate`."""
        return self.evaluate(
            field,
            patch,
            nu=self.need(inputs.nu, "nu"),
            k=self.need(inputs.k, "k"),
        )

    def evaluate(
        self,
        field: CellField,
        patch: PatchFaces,
        *,
        nu: CellField,
        k: CellField,
    ) -> Evaluation:
        """Return the wall turbulent viscosity as a fixed value.

        Parameters
        ----------
        field : CellField
            Scalar field receiving the wall ``nut``.
        patch : PatchFaces
            Wall side to evaluate.
        nu : CellField
            Molecular kinematic viscosity.
        k : CellField
            Turbulent kinetic energy.

        Returns
        -------
        Evaluation
            Fixed ``nut`` and a zero reference gradient.

        Raises
        ------
        ValueError
            ``field``, ``nu`` or ``k`` is not scalar.
        """
        _validate_scalar(field)
        nu_wall = _require_patch_scalar(nu, patch, "nu")
        k_wall = _wall_k(k, patch)
        y_plus = _y_plus(nu_wall, k_wall, patch.wall_law_distance, self.Cmu)
        value = _nutk(y_plus, nu_wall, kappa=self.kappa, E=self.E)
        return (
            patch_fraction(field, patch, 1.0),
            value,
            patch_zero(field, patch),
        )


@dataclass(frozen=True)
class EpsilonWallFunctionBC(CoupledBoundaryCondition):
    """Dissipation in wall cells from the near-wall layer integrals.

    Each cut face spans the wall-normal range ``[y1, y2]`` of its cell,
    ``y1 = c max(s - h/2, 0)`` and ``y2 = c (s + h/2)``, with ``s`` the
    axial distance to the wall, ``h/2`` the half width and ``c`` the axis
    cosine. The log layer above the sublayer ``y_v`` dissipates
    ``u_k^3 / (kappa y)`` and the sublayer ``2 nu k / y_v^2``. The cell
    value is the mean of those integrals over ``[y1, y2]``, weighted by
    ``|Sf| c (y2 - y1)`` over its wall faces, see
    :func:`wall_cell_dissipation`. On a flat domain wall the weight is the
    cell volume. The face value equals that adjacent cell value.

    YAML name: ``epsilonWallFunction``.
    """

    Cmu: float = 0.09
    kappa: float = 0.41
    E: float = 9.8
    type: ClassVar[BoundaryConditionType] = (
        BoundaryConditionType.EPSILON_WALL_FUNCTION
    )
    marks_wall: ClassVar[bool] = True
    fixes_value: ClassVar[bool] = True
    assignable: ClassVar[bool] = False

    @override
    def evaluate_with(
        self, field: CellField, patch: PatchFaces, inputs: BoundaryInputs
    ) -> Evaluation:
        """Evaluate from the shared coupling inputs; see :meth:`evaluate`."""
        cell_values = inputs.wall_cell_values
        if cell_values is None:
            wall = wall_cell_dissipation(
                field,
                nu=self.need(inputs.nu, "nu"),
                k=self.need(inputs.k, "k"),
            )
            cell_values = (
                field.data
                if wall is None
                else torch.where(wall[1], wall[0], field.data)
            )
        return self.evaluate(field, patch, cell_values=cell_values)

    def evaluate(
        self,
        field: CellField,
        patch: PatchFaces,
        *,
        cell_values: Tensor,
    ) -> Evaluation:
        """Return the adjacent cell value of ``wall_cell_dissipation``.

        Parameters
        ----------
        field : CellField
            Dissipation rate.
        patch : PatchFaces
            Wall faces.
        cell_values : Tensor
            Cell dissipation from :func:`wall_cell_dissipation`, ``[C]``.

        Returns
        -------
        Evaluation
            Fixed-value coefficients.
        """
        _validate_scalar(field)
        return (
            patch_fraction(field, patch, 1.0),
            cell_values[patch.adj_cells],
            patch_zero(field, patch),
        )

    def face_layer(
        self, patch: PatchFaces, *, nu: CellField, k: CellField
    ) -> WallLayer:
        """Near-wall layer of each face of ``patch``.

        Parameters
        ----------
        patch : PatchFaces
            Wall faces.
        nu : CellField
            Molecular kinematic viscosity.
        k : CellField
            Turbulent kinetic energy.

        Returns
        -------
        WallLayer
            Velocity scale and layer integrals per face.
        """
        nu_wall = torch.maximum(
            _require_patch_scalar(nu, patch, "nu"), small_like(patch.mag_d)
        )
        k_wall = _wall_k(k, patch)
        u_k = self.Cmu**0.25 * torch.sqrt(k_wall)
        cosine = patch.axis_cosine
        s = patch.mag_d
        half = patch.half_width
        y1 = cosine * torch.clamp(s - half, min=0.0)
        y2 = cosine * (s + half)
        y_v = sublayer_thickness(nu_wall, u_k, kappa=self.kappa, E=self.E)
        log_weight, sublayer = layer_integrals(y1, y2, y_v)
        return WallLayer(
            nu=nu_wall,
            k=k_wall,
            u_k=u_k,
            log_weight=log_weight,
            sublayer=sublayer,
            weight=patch.mag_Sf * cosine * (y2 - y1),
        )

    def face_dissipation(
        self, patch: PatchFaces, *, nu: CellField, k: CellField
    ) -> tuple[Tensor, Tensor]:
        """``|Sf| c`` times the dissipation integral of each face.

        Dividing by :attr:`WallLayer.weight` gives the mean over the layer.

        Parameters
        ----------
        patch : PatchFaces
            Wall faces.
        nu : CellField
            Molecular kinematic viscosity.
        k : CellField
            Turbulent kinetic energy.

        Returns
        -------
        tuple of Tensor
            Dissipation times weight and the weight, each ``[Fp]``.
        """
        layer = self.face_layer(patch, nu=nu, k=k)
        y_lam = y_plus_laminar(kappa=self.kappa, E=self.E, like=layer.u_k)
        log_part = layer.u_k**3 * layer.log_weight / self.kappa
        # 2 nu k / y_v^2 with y_v = nu y+_lam / u_k, finite when u_k = 0.
        sublayer_part = (
            2.0 * layer.k * layer.u_k**2 / (layer.nu * y_lam**2)
        ) * layer.sublayer
        integral = patch.mag_Sf * patch.axis_cosine * (log_part + sublayer_part)
        return integral, layer.weight


@dataclass(frozen=True)
class WallLayer:
    """Near-wall layer quantities of each wall face.

    Attributes
    ----------
    nu : Tensor
        Positive molecular viscosity of the adjacent cell.
    k : Tensor
        Nonnegative turbulent kinetic energy of the adjacent cell.
    u_k : Tensor
        Velocity scale ``Cmu^(1/4) sqrt(k)``.
    log_weight : Tensor
        Integral of ``1/y`` over the log-layer part of the cell.
    sublayer : Tensor
        Length of the cell inside the viscous sublayer.
    weight : Tensor
        ``|Sf| c (y2 - y1)``, the measure a cell average divides by.
    """

    nu: Tensor
    k: Tensor
    u_k: Tensor
    log_weight: Tensor
    sublayer: Tensor
    weight: Tensor


def weighted_cell_mean(total: Tensor, weight: Tensor) -> tuple[Tensor, Tensor]:
    """Divide summed face integrals by their summed weight.

    Parameters
    ----------
    total : Tensor
        Weighted face integrals summed per cell, ``[C]``.
    weight : Tensor
        Face weights summed per cell, ``[C]``.

    Returns
    -------
    tuple of Tensor
        Cell means, zero without weight, and the mask of weighted cells.
    """
    has_wall = weight > 0
    safe = torch.where(has_wall, weight, torch.ones_like(weight))
    mean = torch.where(has_wall, total / safe, torch.zeros_like(total))
    return mean, has_wall


def wall_cell_dissipation(
    field: CellField, *, nu: CellField, k: CellField
) -> tuple[Tensor, Tensor] | None:
    """Cell dissipation from every ``epsilonWallFunction`` face.

    Parameters
    ----------
    field : CellField
        Dissipation rate carrying the boundary conditions.
    nu : CellField
        Molecular kinematic viscosity.
    k : CellField
        Turbulent kinetic energy.

    Returns
    -------
    tuple of Tensor, optional
        Cell values ``[C]`` and the mask of cells with a weighted wall
        face, or ``None`` without any such face. A face whose layer has
        no wall-normal extent carries no weight.
    """
    boundary = field.boundary
    if boundary is None:
        return None
    total = torch.zeros_like(field.data)
    weight = torch.zeros_like(field.data)
    for name, condition in boundary.patches.items():
        if not isinstance(condition, EpsilonWallFunctionBC):
            continue
        for patch in field.grid.patches[name]:
            if patch.num_faces == 0:
                continue
            value, face_weight = condition.face_dissipation(patch, nu=nu, k=k)
            total = total.index_add(0, patch.adj_cells, value)
            weight = weight.index_add(0, patch.adj_cells, face_weight)
    mean, has_wall = weighted_cell_mean(total, weight)
    if not bool(has_wall.any()):
        return None
    return mean, has_wall


@dataclass(frozen=True)
class NutUSpaldingWallFunctionBC(CoupledBoundaryCondition):
    """Eddy viscosity from Spalding's law fitted to the wall shear.

    Solves for friction velocity ``u_tau``, then sets
    ``nut = u_tau^2 / |snGrad(U)| - nu``
    (OpenFOAM ``nutUSpaldingWallFunction``).
    """

    kappa: float = 0.41
    E: float = 9.8
    n_iterations: int = 25
    tolerance: float = 0.01
    type: ClassVar[BoundaryConditionType] = (
        BoundaryConditionType.NUT_U_SPALDING_WALL_FUNCTION
    )
    marks_wall: ClassVar[bool] = True
    fixes_value: ClassVar[bool] = True
    assignable: ClassVar[bool] = False

    @override
    def evaluate_with(
        self, field: CellField, patch: PatchFaces, inputs: BoundaryInputs
    ) -> Evaluation:
        """Evaluate from the shared coupling inputs; see :meth:`evaluate`."""
        return self.evaluate(
            field,
            patch,
            U=self.need(inputs.U, "U"),
            nu=self.need(inputs.nu, "nu"),
        )

    def evaluate(
        self,
        field: CellField,
        patch: PatchFaces,
        *,
        U: CellField,
        nu: CellField,
    ) -> Evaluation:
        """Return ``nut`` from the solved friction velocity.

        Parameters
        ----------
        field : CellField
            Scalar field receiving the wall ``nut``.
        patch : PatchFaces
            Wall side to evaluate.
        U : CellField
            Velocity.
        nu : CellField
            Molecular kinematic viscosity.

        Returns
        -------
        Evaluation
            Fixed ``nut`` from the friction velocity.

        Raises
        ------
        ValueError
            ``field`` or ``nu`` is not scalar, or ``U`` is not a vector.
        """
        _validate_scalar(field)
        velocity = _require_patch_vector(U, patch, "U")
        normal = patch.wall_normal
        tangential = (
            velocity - (velocity * normal).sum(dim=-1, keepdim=True) * normal
        )
        speed = torch.linalg.vector_norm(tangential, dim=-1)
        nu_wall = _require_patch_scalar(nu, patch, "nu")
        distance = patch.wall_law_distance
        stored = _stored_face(field, patch)
        nut = torch.zeros_like(speed) if stored is None else stored
        value = _spalding_nut(
            speed,
            distance,
            nu_wall,
            nut,
            kappa=self.kappa,
            e_coeff=self.E,
            n_iterations=self.n_iterations,
            tolerance=self.tolerance,
        )
        return (
            patch_fraction(field, patch, 1.0),
            value,
            patch_zero(field, patch),
        )


@dataclass(frozen=True)
class AlphatWallFunctionBC(CoupledBoundaryCondition):
    """OpenFOAM incompressible ``alphatJayatillekeWallFunction``.

    ``y+`` uses ``Cmu^{1/4} sqrt(k) y / nu``. Below the thermal sublayer
    thickness ``alphat`` is zero; above it

    ``alphat = nu (y+ / (Prt (1/kappa ln(E y+) + P)) - 1/Pr)``.
    """

    Cmu: float = 0.09
    kappa: float = 0.41
    E: float = 9.8
    Pr: float = 0.7
    Prt: float = 0.85
    type: ClassVar[BoundaryConditionType] = (
        BoundaryConditionType.ALPHAT_WALL_FUNCTION
    )
    fixes_value: ClassVar[bool] = True
    assignable: ClassVar[bool] = False

    @override
    def evaluate_with(
        self, field: CellField, patch: PatchFaces, inputs: BoundaryInputs
    ) -> Evaluation:
        """Evaluate from the shared coupling inputs; see :meth:`evaluate`."""
        return self.evaluate(
            field,
            patch,
            nu=self.need(inputs.nu, "nu"),
            k=self.need(inputs.k, "k"),
            pr=inputs.pr,
            prt=inputs.prt,
        )

    def evaluate(
        self,
        field: CellField,
        patch: PatchFaces,
        *,
        nu: CellField,
        k: CellField,
        pr: float | Tensor | None = None,
        prt: float | Tensor | None = None,
    ) -> Evaluation:
        """Return the Jayatilleke wall ``alphat``.

        Parameters
        ----------
        field : CellField
            Scalar field receiving the wall ``alphat``.
        patch : PatchFaces
            Wall side to evaluate.
        nu : CellField
            Molecular kinematic viscosity.
        k : CellField
            Turbulent kinetic energy.
        pr : float or Tensor or None, optional
            Molecular Prandtl number, or the condition's ``Pr`` when
            omitted.
        prt : float or Tensor or None, optional
            Turbulent Prandtl number, or the condition's ``Prt`` when
            omitted.

        Returns
        -------
        Evaluation
            Fixed wall ``alphat`` and a zero reference gradient.

        Raises
        ------
        ValueError
            ``field``, ``nu`` or ``k`` is not scalar.
        """
        _validate_scalar(field)
        nu_wall = _require_patch_scalar(nu, patch, "nu")
        k_wall = _wall_k(k, patch)
        distance = patch.wall_law_distance
        pr = torch.as_tensor(
            self.Pr if pr is None else pr,
            dtype=nu_wall.dtype,
            device=nu_wall.device,
        )
        prt = torch.as_tensor(
            self.Prt if prt is None else prt,
            dtype=nu_wall.dtype,
            device=nu_wall.device,
        )
        y_plus = _y_plus(nu_wall, k_wall, distance, self.Cmu)
        prat = pr / prt
        jay = _jayatilleke_p(prat)
        y_therm = _y_plus_therm(self.kappa, self.E, jay, prat, y_plus)
        log_arg = torch.clamp(self.E * y_plus, min=1.0)
        thermal = prt * (torch.log(log_arg) / self.kappa + jay)
        alphat = nu_wall * (
            y_plus / torch.clamp(thermal, min=small_like(y_plus)) - 1.0 / pr
        )
        value = torch.where(
            y_plus > y_therm,
            torch.clamp(alphat, min=0.0),
            torch.zeros_like(nu_wall),
        )
        return (
            patch_fraction(field, patch, 1.0),
            value,
            patch_zero(field, patch),
        )


def _y_plus(nu: Tensor, k: Tensor, distance: Tensor, cmu: float) -> Tensor:
    """Dimensionless wall distance: Cmu^(1/4) sqrt(k) y / nu."""
    return (
        cmu**0.25 * distance * torch.sqrt(k) / torch.maximum(nu, small_like(nu))
    )


def _nutk(y_plus: Tensor, nu: Tensor, *, kappa: float, E: float) -> Tensor:
    """OpenFOAM ``nutkWallFunction::nut``.

    Parameters
    ----------
    y_plus : Tensor
        ``Cmu^(1/4) sqrt(k) y / nu`` on each wall face.
    nu : Tensor
        Molecular kinematic viscosity on the same faces.
    kappa : float
        The von Karman constant.
    E : float
        Log-law roughness constant.

    Returns
    -------
    Tensor
        Zero at or below ``y+_lam``, otherwise the log-law eddy viscosity.
    """
    turbulent = y_plus > y_plus_lam(kappa=kappa, E=E)
    # ``ln(E y+)`` is evaluated only in the log layer, where it exceeds 1.
    argument = torch.where(turbulent, E * y_plus, torch.ones_like(y_plus))
    ratio = kappa * y_plus / torch.log(argument) - 1.0
    return torch.where(turbulent, nu * ratio, torch.zeros_like(nu))


def _wall_k(k: CellField, patch: PatchFaces) -> Tensor:
    """Non-negative near-wall turbulent kinetic energy."""
    return torch.clamp(_require_patch_scalar(k, patch, "k"), min=0.0)


def _jayatilleke_p(prat: Tensor) -> Tensor:
    """Jayatilleke smoothing ``P(Pr/Prt)``."""
    return 9.24 * (prat**0.75 - 1.0) * (1.0 + 0.28 * torch.exp(-0.007 * prat))


def _y_plus_therm(
    kappa: float,
    e_coeff: float,
    jay: Tensor,
    prat: Tensor,
    like: Tensor,
) -> Tensor:
    """Thermal sublayer edge ``y+`` of the Jayatilleke wall function."""
    ypt = like.new_tensor(11.0)
    for _ in range(10):
        f = ypt - (torch.log(e_coeff * ypt) / kappa + jay) / prat
        df = 1.0 - 1.0 / (ypt * kappa * prat)
        ypt = torch.clamp(ypt - f / df, min=1.0e-6)
    return ypt


def _spalding_utau(
    speed: Tensor,
    distance: Tensor,
    nu: Tensor,
    *,
    kappa: float = 0.41,
    E: float = 9.8,
    n_iterations: int = 25,
    tolerance: float = 0.01,
    nut: Tensor | None = None,
) -> Tensor:
    """Friction velocity of the Spalding law, OpenFOAM ``calcUTau``.

    Cold starts from a laminar seed can need more than OpenFOAM's default
    ten Newton steps before ``kappa u+`` leaves the ``exp`` overflow
    clamp, so the default iteration count is 25.
    """
    grad = speed / distance
    floor = rootvsmall_like(speed)
    seed = torch.zeros_like(speed) if nut is None else nut
    ut = torch.sqrt(torch.clamp((seed + nu) * grad, min=0.0))
    active = ut > floor
    for _ in range(n_iterations):
        if not active.any():
            break
        ut_safe = torch.clamp(ut, min=floor)
        ku = torch.clamp(kappa * speed / ut_safe, max=50.0)
        fk = torch.exp(ku) - 1.0 - ku * (1.0 + 0.5 * ku)
        residual = (
            -ut * distance / nu + speed / ut_safe + (fk - ku**3 / 6.0) / E
        )
        derivative = (
            distance / nu + speed / ut_safe**2 + ku * fk / (E * ut_safe)
        )
        updated = torch.clamp(ut + residual / derivative, min=0.0)
        err = torch.abs((ut - updated) / ut_safe)
        ut = torch.where(active, updated, ut)
        active = active & (ut > floor) & (err > tolerance)
    return ut


def _spalding_nut(
    speed: Tensor,
    distance: Tensor,
    nu: Tensor,
    nut: Tensor,
    *,
    kappa: float,
    e_coeff: float,
    n_iterations: int,
    tolerance: float,
) -> Tensor:
    """OpenFOAM ``calcNut`` from ``calcUTau``."""
    grad = speed / distance
    floor = rootvsmall_like(speed)
    ut = _spalding_utau(
        speed,
        distance,
        nu,
        kappa=kappa,
        E=e_coeff,
        n_iterations=n_iterations,
        tolerance=tolerance,
        nut=nut,
    )
    return torch.clamp(ut**2 / torch.clamp(grad, min=floor) - nu, min=0.0)


def _stored_face(field: CellField, patch: PatchFaces) -> Tensor | None:
    """Return the boundary value, or ``None`` when the patch is unset."""
    boundary = field.boundary
    if boundary is None or boundary.values is None:
        return None
    psi = boundary.values.psi
    values = psi.boundary_side(patch.kind, patch.side)[patch.idx]
    if values.ndim != 1:
        return None
    return values


def _require_patch_scalar(
    field: CellField, patch: PatchFaces, name: str
) -> Tensor:
    if not field.is_scalar:
        raise ValueError(f"wall function requires scalar {name}")
    return field.data[patch.adj_cells]


def _require_patch_vector(
    field: CellField, patch: PatchFaces, name: str
) -> Tensor:
    if field.component_shape != (3,):
        raise ValueError(f"wall function requires vector {name}")
    return field.data[patch.adj_cells]


def _validate_scalar(field: CellField) -> None:
    if not field.is_scalar:
        raise ValueError(f"{field.name or 'wall field'} must be scalar")
