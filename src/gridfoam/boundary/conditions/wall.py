"""Wall turbulence boundary conditions.

``nutkWallFunction``, ``alphatWallFunction``, ``epsilonWallFunction`` and
``omegaWallFunction`` average the wall law over the wall-normal extent of
the wall cell instead of reading it at the cell centre, unlike OpenFOAM.
A cut cell whose centre lies almost on the wall then still carries the
mean velocity, temperature and dissipation of the layer it covers. With
a zero-width extent ``nutkWallFunction`` and ``alphatWallFunction``
reduce to OpenFOAM's ``nutkWallFunction`` and incompressible
``alphatJayatillekeWallFunction``. They read only the adjacent cell and
the face axis, so thin bodies and narrow gaps need no neighbour, and the
values stay finite as ``y`` tends to zero or the axis grazes the wall.
Domain walls use the same formulas with an axis cosine of one.

``nutUSpaldingWallFunction`` follows OpenFOAM's ``calcUTau``.
``kqRWallFunction`` is a named ``zeroGradient`` condition.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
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
    LocalBoundaryCondition,
    require_input,
)
from gridfoam.boundary.conditions.wall_law import (
    WallLayer,
    layer_alphat,
    layer_integrals,
    layer_nut,
    spalding_nut,
    sublayer_thickness,
    weighted_cell_mean,
    y_plus_laminar,
)
from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid._patch_faces import PatchFaces
from gridfoam.meta.enums import BoundaryConditionType
from gridfoam.utils.safe import small_like


def wall_extent(patch: PatchFaces) -> tuple[Tensor, Tensor]:
    """Wall-normal extent ``[y1, y2]`` of each wall cell.

    The cell spans ``s - h`` to ``s + h`` along the face axis, where ``s``
    is the axial distance of its centre to the wall and ``h`` its half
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
    """Eddy viscosity on a wall from the cell-averaged wall law.

    With ``u_k = Cmu^(1/4) sqrt(k)``, the wall flux ``(nu + nut) U_P / y_c``
    must give the shear ``u_k^2`` when the cell value ``U_P`` is the wall
    law averaged over the cell's wall-normal extent ``[y1, y2]``; see
    :func:`~gridfoam.boundary.conditions.wall_law.layer_nut`. ``y_c`` is
    the distance of the cell centre. On a uniform domain wall
    ``[y1, y2] = [0, 2 y_c]``. Reading the law at the centre instead, as
    OpenFOAM does, lets a cut cell whose centre lies almost on the wall
    pin a near-zero velocity and shift the whole profile.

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
            centre=patch.wall_law_distance,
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


class IWallCellFunction(ABC):
    """A wall function that fixes the value of every wall-adjacent cell.

    The cell value is the mean of a wall-law profile over the cell's
    wall-normal extent ``[y1, y2]`` (see :func:`wall_extent`), weighted by
    ``|Sf| c (y2 - y1)`` over the cell's wall faces; see
    :func:`wall_cell_values`. The transport model pins those cells and
    replaces their production with the wall-shear work, so the same
    near-wall layer drives both.
    """

    @abstractmethod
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

    @abstractmethod
    def face_integral(
        self, patch: PatchFaces, *, nu: CellField, k: CellField
    ) -> tuple[Tensor, Tensor]:
        """``|Sf| c`` times the integral of the profile over each face layer.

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
            Integral times ``|Sf| c`` and the weight, each ``[Fp]``.
        """

    @abstractmethod
    def shear_work(self, layer: WallLayer) -> Tensor:
        """Log-layer velocity gradient integrated over each face layer.

        Multiplied by the wall shear stress and ``|Sf|``, this is the
        production that replaces the strain production in the wall cell.

        Parameters
        ----------
        layer : WallLayer
            Layer of each face from :meth:`face_layer`.

        Returns
        -------
        Tensor
            ``u_k log_weight / kappa`` per face.
        """


@final
@dataclass(frozen=True)
class EpsilonWallFunctionBC(CoupledBoundaryCondition, IWallCellFunction):
    """Dissipation in wall cells from the near-wall layer integrals.

    Each face spans the wall-normal range ``[y1, y2]`` of its cell (see
    :func:`wall_extent`). The log layer above the sublayer ``y_v``
    dissipates ``u_k^3 / (kappa y)`` and the sublayer ``2 nu k / y_v^2``.
    The cell value is the mean of those integrals, see
    :func:`wall_cell_values`. On a flat domain wall the weight is the cell
    volume. The face value equals that adjacent cell value.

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
        return _face_layer(
            patch, nu=nu, k=k, Cmu=self.Cmu, kappa=self.kappa, E=self.E
        )

    @override
    def face_integral(
        self, patch: PatchFaces, *, nu: CellField, k: CellField
    ) -> tuple[Tensor, Tensor]:
        layer = self.face_layer(patch, nu=nu, k=k)
        y_lam = y_plus_laminar(kappa=self.kappa, E=self.E, like=layer.u_k)
        log_part = layer.u_k**3 * layer.log_weight / self.kappa
        # 2 nu k / y_v^2 with y_v = nu y+_lam / u_k, finite when u_k = 0.
        sublayer_part = (
            2.0 * layer.k * layer.u_k**2 / (layer.nu * y_lam**2)
        ) * layer.sublayer
        integral = patch.mag_Sf * patch.axis_cosine * (log_part + sublayer_part)
        return integral, layer.weight

    @override
    def shear_work(self, layer: WallLayer) -> Tensor:
        return layer.u_k * layer.log_weight / self.kappa


@final
@dataclass(frozen=True)
class OmegaWallFunctionBC(CoupledBoundaryCondition, IWallCellFunction):
    """Specific dissipation in wall cells from the near-wall layer.

    The profile is ``epsilon / (Cmu k)`` of the ``epsilonWallFunction``
    profile: ``u_k / (sqrt(Cmu) kappa y)`` in the log layer and
    ``2 nu / (Cmu y_v^2)`` in the sublayer. The viscous solution
    ``6 nu / (beta1 y^2)`` is not used: it diverges as ``y`` tends to zero,
    so its layer mean does not exist, and its sublayer dissipation
    ``betaStar k omega`` is about four times that of the epsilon wall
    function, which starves the wall-cell ``k`` and lifts the velocity
    profile whenever the cell reaches into the sublayer. With this
    profile ``betaStar k omega`` equals the dissipation of the epsilon
    wall function, so both closures balance the wall-cell ``k`` alike.
    The cell value is the mean over ``[y1, y2]``, so a cut cell whose
    centre lies on the wall stays finite. OpenFOAM's
    ``omegaWallFunction`` instead blends both branches at the cell centre.

    YAML name: ``omegaWallFunction``.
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
        return _face_layer(
            patch, nu=nu, k=k, Cmu=self.Cmu, kappa=self.kappa, E=self.E
        )

    @override
    def face_integral(
        self, patch: PatchFaces, *, nu: CellField, k: CellField
    ) -> tuple[Tensor, Tensor]:
        layer = self.face_layer(patch, nu=nu, k=k)
        y_lam = y_plus_laminar(kappa=self.kappa, E=self.E, like=layer.u_k)
        log_part = layer.u_k * layer.log_weight / (self.Cmu**0.5 * self.kappa)
        # 2 nu / (Cmu y_v^2) with y_v = nu y+_lam / u_k, zero when u_k = 0.
        sublayer_part = 2.0 * layer.u_k**2 / (self.Cmu * y_lam**2 * layer.nu)
        integral = (
            patch.mag_Sf
            * patch.axis_cosine
            * (log_part + sublayer_part * layer.sublayer)
        )
        return integral, layer.weight

    @override
    def shear_work(self, layer: WallLayer) -> Tensor:
        return layer.u_k * layer.log_weight / self.kappa


def _face_layer(
    patch: PatchFaces,
    *,
    nu: CellField,
    k: CellField,
    Cmu: float,
    kappa: float,
    E: float,
) -> WallLayer:
    """Velocity scale and layer integrals of each wall face."""
    nu_wall = torch.maximum(
        _require_patch_scalar(nu, patch, "nu"), small_like(patch.mag_d)
    )
    k_wall = _wall_k(k, patch)
    u_k = Cmu**0.25 * torch.sqrt(k_wall)
    y1, y2 = wall_extent(patch)
    y_v = sublayer_thickness(nu_wall, u_k, kappa=kappa, E=E)
    log_weight, sublayer = layer_integrals(y1, y2, y_v)
    return WallLayer(
        nu=nu_wall,
        k=k_wall,
        u_k=u_k,
        log_weight=log_weight,
        sublayer=sublayer,
        weight=patch.mag_Sf * patch.axis_cosine * (y2 - y1),
    )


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
    """Fixed value equal to the adjacent cell's entry of ``cell_values``."""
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
    """Wall ``alphat`` from the cell-averaged Jayatilleke thermal law.

    With ``u_k = Cmu^(1/4) sqrt(k)``, the wall flux
    ``(nu/Pr + alphat) (T_w - T_P) / y_c`` must carry the wall heat flux
    when the cell value ``T_P`` is the thermal law averaged over the
    cell's wall-normal extent ``[y1, y2]``; see
    :func:`~gridfoam.boundary.conditions.wall_law.layer_alphat`. The law
    is ``Pr y+`` inside the thermal sublayer and
    ``Prt (ln(E y+)/kappa + P)`` above it. With a zero-width extent this
    is OpenFOAM's incompressible ``alphatJayatillekeWallFunction``; reading
    the law at the centre lets a cut cell whose centre lies almost on the
    wall shift the whole temperature profile, as ``nutkWallFunction``
    does for velocity.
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
            centre=patch.wall_law_distance,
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
