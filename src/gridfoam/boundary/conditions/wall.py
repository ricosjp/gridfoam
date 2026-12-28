"""Wall turbulence boundary conditions.

``nutkWallFunction`` and ``alphatWallFunction`` average the wall law over
the wall-normal extent of the wall cell instead of reading it at the cell
center, unlike OpenFOAM: the wall flux of momentum or heat then matches a
cell value that is the mean velocity or temperature of the layer it
covers, wherever the cut puts the center. With a zero-width extent they
reduce to OpenFOAM's ``nutkWallFunction`` and incompressible
``alphatJayatillekeWallFunction``. ``epsilonWallFunction`` and
``omegaWallFunction`` fix the wall cell to the wall law read at the
centroid of the fluid part of that extent, which is the cell center on a
domain wall. They read only the adjacent cell and
the face axis, so thin bodies and narrow gaps need no neighbour, and the
values stay finite as ``y`` tends to zero or the axis grazes the wall.
Domain walls use the same formulas with an axis cosine of one.

``nutUSpaldingWallFunction`` follows OpenFOAM's ``calcUTau``.
``kqRWallFunction`` is a named ``zeroGradient`` condition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, final, override

import torch
from torch import Tensor

from gridfoam.boundary.conditions.helpers import (
    patch_fraction,
    patch_zero,
)
from gridfoam.boundary.conditions.interfaces import (
    BoundaryInputs,
    CoupledBoundaryCondition,
    Evaluation,
    IWallCellFunction,
    LocalBoundaryCondition,
    require_input,
)
from gridfoam.boundary.conditions.wall_law import (
    WallLayer,
    layer_alphat,
    layer_nut,
    spalding_nut,
    weighted_cell_mean,
    y_plus_laminar,
)
from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.enums import BoundaryConditionType
from gridfoam.utils.safe import small_like


def wall_extent(patch: PatchFaces) -> tuple[Tensor, Tensor]:
    """Wall-normal extent ``[y1, y2]`` of each wall cell.

    The cell spans ``s - h`` to ``s + h`` along the face axis, where ``s``
    is the axial distance of its center to the wall and ``h`` its half
    width. The part beyond the wall is dropped and the axis is projected
    on the wall normal, so ``y1`` is zero when the wall cuts the cell.

    Parameters
    ----------
    patch : PatchFaces
        Wall faces.

    Returns
    -------
    tuple of Tensor
        ``y1`` and ``y2`` per face.
    """
    cosine = patch.axis_cosine
    lower = cosine * torch.clamp(patch.mag_d - patch.half_width, min=0.0)
    return lower, cosine * (patch.mag_d + patch.half_width)


@final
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


@final
@dataclass(frozen=True)
class NutKWallFunctionBC(CoupledBoundaryCondition):
    """Compute wall eddy viscosity from cell-averaged velocity.

    Use ``nutkWallFunction`` when the adjacent cell stores turbulent
    kinetic energy ``k``. Averaging the wall law over the fluid part of
    the cell avoids pinning the velocity near zero when the cell center
    lies close to a cut wall.

    Attributes
    ----------
    Cmu : float
        Sets the velocity scale ``u_k = Cmu^(1/4) sqrt(k)``.
    kappa : float
        Von Kármán constant for the velocity profile.
    E : float
        Sets the intercept of the logarithmic velocity profile.

    Notes
    -----
    The wall flux ``(nu + nut) U_P / y_c`` recovers the shear ``u_k^2``
    when ``U_P`` is the mean over the wall-normal extent ``[y1, y2]``.
    For a uniform domain wall this interval is ``[0, 2 y_c]``, where
    ``y_c`` is the cell center distance. See
    :func:`~gridfoam.boundary.conditions.wall_law.layer_nut`.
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
            nu=require_input(self, inputs.nu, "nu"),
            k=require_input(self, inputs.k, "k"),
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
        nu_wall = torch.maximum(
            _require_patch_scalar(nu, patch, "nu"), small_like(patch.mag_d)
        )
        u_k = self.Cmu**0.25 * torch.sqrt(_wall_k(k, patch))
        y1, y2 = wall_extent(patch)
        value = layer_nut(
            nu_wall,
            u_k,
            center=patch.wall_law_distance,
            lower=y1,
            upper=y2,
            kappa=self.kappa,
            E=self.E,
        )
        return (
            patch_fraction(field, patch, 1.0),
            value,
            patch_zero(field, patch),
        )


@final
@dataclass(frozen=True)
class EpsilonWallFunctionBC(CoupledBoundaryCondition, IWallCellFunction):
    """Set turbulent dissipation in wall cells and on their boundary faces.

    ``epsilonWallFunction`` evaluates the wall law at the centroid of
    the fluid part of each cell. The face takes the adjacent cell value.

    Attributes
    ----------
    Cmu : float
        Relates turbulent kinetic energy to ``u_k = Cmu^(1/4) sqrt(k)``.
    kappa : float
        Von Kármán constant in the logarithmic dissipation law.
    E : float
        Log-law constant used to locate the viscous sublayer edge.

    Notes
    -----
    At centroid distance ``y_c`` the dissipation is
    ``u_k^3 / (kappa y_c)`` above the sublayer edge ``y+_lam`` and
    ``2 nu k / y_c^2`` below or at it.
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
        return _evaluate_wall_cells(self, field, patch, inputs)

    def evaluate(
        self,
        field: CellField,
        patch: PatchFaces,
        *,
        cell_values: Tensor,
    ) -> Evaluation:
        """Return the adjacent cell value of :func:`wall_cell_values`.

        Parameters
        ----------
        field : CellField
            Dissipation rate.
        patch : PatchFaces
            Wall faces.
        cell_values : Tensor
            Cell dissipation from :func:`wall_cell_values`, ``[C]``.

        Returns
        -------
        Evaluation
            Fixed-value coefficients.
        """
        return _adjacent_cell_value(field, patch, cell_values)

    @override
    def face_layer(
        self, patch: PatchFaces, *, nu: CellField, k: CellField
    ) -> WallLayer:
        return _face_layer(patch, nu=nu, k=k, Cmu=self.Cmu)

    @override
    def face_integral(
        self, patch: PatchFaces, *, nu: CellField, k: CellField
    ) -> tuple[Tensor, Tensor]:
        layer = self.face_layer(patch, nu=nu, k=k)
        logged, distance = _log_region(layer, kappa=self.kappa, E=self.E)
        log_value = layer.u_k**3 / (self.kappa * distance)
        viscous = 2.0 * layer.nu * layer.k / (distance * distance)
        value = torch.where(logged, log_value, viscous)
        return _weighted(value, layer)

    @override
    def log_gradient(self, layer: WallLayer) -> Tensor:
        return _log_gradient(layer, kappa=self.kappa, E=self.E)


@final
@dataclass(frozen=True)
class OmegaWallFunctionBC(CoupledBoundaryCondition, IWallCellFunction):
    """Set specific dissipation in wall cells and on their boundary faces.

    ``omegaWallFunction`` computes ``epsilon / (Cmu k)`` using the same
    centroid and sublayer transition as :class:`EpsilonWallFunctionBC`.
    This keeps the turbulent kinetic energy balance consistent between
    the two closures.

    Attributes
    ----------
    Cmu : float
        Relates specific dissipation to ``epsilon`` and ``k``.
    kappa : float
        Von Kármán constant in the logarithmic specific dissipation law.
    E : float
        Log-law constant used to locate the viscous sublayer edge.

    Notes
    -----
    The two branches give ``u_k / (sqrt(Cmu) kappa y_c)`` in the log
    layer and ``2 nu / (Cmu y_c^2)`` in the viscous sublayer. OpenFOAM
    blends branches and uses ``6 nu / (beta1 y^2)`` in the sublayer.
    That viscous value would increase ``betaStar k omega`` by about a
    factor of four and deplete wall-cell ``k``.
    """

    Cmu: float = 0.09
    kappa: float = 0.41
    E: float = 9.8
    type: ClassVar[BoundaryConditionType] = (
        BoundaryConditionType.OMEGA_WALL_FUNCTION
    )
    marks_wall: ClassVar[bool] = True
    fixes_value: ClassVar[bool] = True
    assignable: ClassVar[bool] = False

    @override
    def evaluate_with(
        self, field: CellField, patch: PatchFaces, inputs: BoundaryInputs
    ) -> Evaluation:
        """Evaluate from the shared coupling inputs; see :meth:`evaluate`."""
        return _evaluate_wall_cells(self, field, patch, inputs)

    def evaluate(
        self,
        field: CellField,
        patch: PatchFaces,
        *,
        cell_values: Tensor,
    ) -> Evaluation:
        """Return the adjacent cell value of :func:`wall_cell_values`.

        Parameters
        ----------
        field : CellField
            Specific dissipation rate.
        patch : PatchFaces
            Wall faces.
        cell_values : Tensor
            Cell ``omega`` from :func:`wall_cell_values`, ``[C]``.

        Returns
        -------
        Evaluation
            Fixed-value coefficients.
        """
        return _adjacent_cell_value(field, patch, cell_values)

    @override
    def face_layer(
        self, patch: PatchFaces, *, nu: CellField, k: CellField
    ) -> WallLayer:
        return _face_layer(patch, nu=nu, k=k, Cmu=self.Cmu)

    @override
    def face_integral(
        self, patch: PatchFaces, *, nu: CellField, k: CellField
    ) -> tuple[Tensor, Tensor]:
        layer = self.face_layer(patch, nu=nu, k=k)
        logged, distance = _log_region(layer, kappa=self.kappa, E=self.E)
        log_value = layer.u_k / (self.Cmu**0.5 * self.kappa * distance)
        viscous = 2.0 * layer.nu / (self.Cmu * distance * distance)
        value = torch.where(logged, log_value, viscous)
        return _weighted(value, layer)

    @override
    def log_gradient(self, layer: WallLayer) -> Tensor:
        return _log_gradient(layer, kappa=self.kappa, E=self.E)


def _face_layer(
    patch: PatchFaces, *, nu: CellField, k: CellField, Cmu: float
) -> WallLayer:
    """Velocity scale, centroid distance and weight of each wall face."""
    nu_wall = torch.maximum(
        _require_patch_scalar(nu, patch, "nu"), small_like(patch.mag_d)
    )
    k_wall = _wall_k(k, patch)
    y1, y2 = wall_extent(patch)
    return WallLayer(
        nu=nu_wall,
        k=k_wall,
        u_k=Cmu**0.25 * torch.sqrt(k_wall),
        centroid=0.5 * (y1 + y2),
        weight=patch.mag_Sf * patch.axis_cosine * (y2 - y1),
    )


def _log_region(
    layer: WallLayer, *, kappa: float, E: float
) -> tuple[Tensor, Tensor]:
    """Faces whose centroid lies above ``y+_lam``, and a safe distance.

    A face without wall-normal extent carries no weight; its distance is
    replaced by one so the formulas stay finite.
    """
    extent = layer.weight > 0
    distance = torch.where(
        extent, layer.centroid, torch.ones_like(layer.centroid)
    )
    y_lam = y_plus_laminar(kappa=kappa, E=E, like=layer.u_k)
    return layer.u_k * distance / layer.nu > y_lam, distance


def _log_gradient(layer: WallLayer, *, kappa: float, E: float) -> Tensor:
    logged, distance = _log_region(layer, kappa=kappa, E=E)
    gradient = layer.u_k / (kappa * distance)
    return torch.where(logged, gradient, torch.zeros_like(gradient))


def _weighted(value: Tensor, layer: WallLayer) -> tuple[Tensor, Tensor]:
    return value * layer.weight, layer.weight


def _evaluate_wall_cells(
    condition: CoupledBoundaryCondition,
    field: CellField,
    patch: PatchFaces,
    inputs: BoundaryInputs,
) -> Evaluation:
    """Adjacent wall-cell value, computed unless the inputs carry it."""
    cell_values = inputs.wall_cell_values
    if cell_values is None:
        wall = wall_cell_values(
            field,
            nu=require_input(condition, inputs.nu, "nu"),
            k=require_input(condition, inputs.k, "k"),
        )
        cell_values = (
            field.data
            if wall is None
            else torch.where(wall[1], wall[0], field.data)
        )
    return _adjacent_cell_value(field, patch, cell_values)


def _adjacent_cell_value(
    field: CellField, patch: PatchFaces, cell_values: Tensor
) -> Evaluation:
    """Fix the face value to the adjacent cell's entry of ``cell_values``."""
    _validate_scalar(field)
    return (
        patch_fraction(field, patch, 1.0),
        cell_values[patch.adj_cells],
        patch_zero(field, patch),
    )


def wall_cell_values(
    field: CellField, *, nu: CellField, k: CellField
) -> tuple[Tensor, Tensor] | None:
    """Wall-cell values from every :class:`IWallCellFunction` face.

    Parameters
    ----------
    field : CellField
        Field carrying the wall-cell conditions, such as ``epsilon`` or
        ``omega``.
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
        if not isinstance(condition, IWallCellFunction):
            continue
        for patch in field.grid.patches[name]:
            if patch.num_faces == 0:
                continue
            value, face_weight = condition.face_integral(patch, nu=nu, k=k)
            total = total.index_add(0, patch.adj_cells, value)
            weight = weight.index_add(0, patch.adj_cells, face_weight)
    mean, has_wall = weighted_cell_mean(total, weight)
    if not bool(has_wall.any()):
        return None
    return mean, has_wall


@final
@dataclass(frozen=True)
class NutUSpaldingWallFunctionBC(CoupledBoundaryCondition):
    """Eddy viscosity from Spalding's law fitted to the wall shear.

    Solves for friction velocity ``u_tau``, then sets
    ``nut = u_tau^2 / |snGrad(U)| - nu``
    (OpenFOAM ``nutUSpaldingWallFunction``).

    Attributes
    ----------
    kappa : float
        Von Kármán constant in Spalding's law.
    E : float
        Intercept parameter in the exponential term.
    n_iterations : int
        Maximum number of updates to the friction velocity.
    tolerance : float
        Relative change in friction velocity below which a face stops
        updating.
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
            velocity=require_input(self, inputs.velocity, "U"),
            nu=require_input(self, inputs.nu, "nu"),
        )

    def evaluate(
        self,
        field: CellField,
        patch: PatchFaces,
        *,
        velocity: CellField,
        nu: CellField,
    ) -> Evaluation:
        """Return ``nut`` from the solved friction velocity.

        Parameters
        ----------
        field : CellField
            Scalar field receiving the wall ``nut``.
        patch : PatchFaces
            Wall side to evaluate.
        velocity : CellField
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
        face_velocity = _require_patch_vector(velocity, patch, "U")
        normal = patch.wall_normal
        tangential = (
            face_velocity
            - (face_velocity * normal).sum(dim=-1, keepdim=True) * normal
        )
        speed = torch.linalg.vector_norm(tangential, dim=-1)
        nu_wall = _require_patch_scalar(nu, patch, "nu")
        distance = patch.wall_law_distance
        stored = _stored_face(field, patch)
        nut = torch.zeros_like(speed) if stored is None else stored
        value = spalding_nut(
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


@final
@dataclass(frozen=True)
class AlphatWallFunctionBC(CoupledBoundaryCondition):
    """Compute wall thermal diffusivity from the mean temperature profile.

    ``alphatWallFunction`` uses the fluid part of the cell
    to average the thermal wall law. This limits the influence of a cell
    center that lies close to a cut wall.

    Attributes
    ----------
    Cmu : float
        Sets the near-wall velocity scale from turbulent kinetic energy.
    kappa : float
        Von Kármán constant in the logarithmic temperature profile.
    E : float
        Intercept parameter in the logarithmic term.
    Pr : float
        Molecular Prandtl number used when evaluation omits ``pr``.
    Prt : float
        Turbulent Prandtl number used when evaluation omits ``prt``.

    Notes
    -----
    The wall flux is ``(nu/Pr + alphat) (T_w - T_P) / y_c``. The
    Jayatilleke temperature law uses ``Pr y+`` in the thermal sublayer
    and ``Prt (ln(E y+)/kappa + P)`` above it. In the limit of zero
    cell width this recovers OpenFOAM's ``alphatJayatillekeWallFunction``.
    See :func:`~gridfoam.boundary.conditions.wall_law.layer_alphat`.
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
            nu=require_input(self, inputs.nu, "nu"),
            k=require_input(self, inputs.k, "k"),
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
        nu_wall = torch.maximum(
            _require_patch_scalar(nu, patch, "nu"), small_like(patch.mag_d)
        )
        u_k = self.Cmu**0.25 * torch.sqrt(_wall_k(k, patch))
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
        y1, y2 = wall_extent(patch)
        value = layer_alphat(
            nu_wall,
            u_k,
            center=patch.wall_law_distance,
            lower=y1,
            upper=y2,
            pr=pr,
            prt=prt,
            kappa=self.kappa,
            E=self.E,
        )
        return (
            patch_fraction(field, patch, 1.0),
            value,
            patch_zero(field, patch),
        )


def _wall_k(k: CellField, patch: PatchFaces) -> Tensor:
    """Non-negative near-wall turbulent kinetic energy."""
    return torch.clamp(_require_patch_scalar(k, patch, "k"), min=0.0)


def _stored_face(field: CellField, patch: PatchFaces) -> Tensor | None:
    """Return the boundary value, or ``None`` when the patch is unset."""
    boundary = field.boundary
    if boundary is None or boundary.values is None:
        return None
    psi = boundary.values.psi
    values = psi.on_patch(patch)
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
