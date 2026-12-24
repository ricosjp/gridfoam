"""Build and remesh the case grid from the Fluxel configuration."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from copy import copy
from typing import final, override

import fluxel

from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.config.base import Float3
from gridfoam.meta.config.fvschemes import FvSchemesConfig
from gridfoam.meta.config.mesh import (
    CartesianDomainConfig,
    CylindricalDomainConfig,
    GhostCellFluxelConfig,
)
from gridfoam.meta.enums import (
    BoundaryConditionType,
    DomainBoundaryPatch,
    MeshMotion,
    SnGradScheme,
)
from gridfoam.runner.interfaces import IMeshBuilder

logger = logging.getLogger(__name__)

_FIRST_ORDER_ON_HANGING_FACES = (
    SnGradScheme.ORTHOGONAL,
    SnGradScheme.UNCORRECTED,
)


@final
class CaseMesh(IMeshBuilder):
    """Axis-projected grid owned by one case.

    A dynamic immersed boundary keeps an ``ApibmSession`` so later calls
    can rebuild the mesh. A static case builds the mesh once.
    """

    def __init__(self, config: GridfoamConfig) -> None:
        fluxel_config = config.fluxel
        if isinstance(fluxel_config, GhostCellFluxelConfig):
            raise NotImplementedError(
                "ghost-cell meshes are not supported by this runner"
            )
        simulator = config.simulator
        self._dtype = simulator.dtype
        self._device = simulator.torch_device
        self._motion = fluxel_config.motion
        self._target_level = fluxel_config.target_level
        self._regions = fluxel_config.get_refinement_regions()
        self._empty = _empty_domain_patches(config)
        self._schemes = simulator.fv_schemes
        self._warned_hanging = False
        mesh_path = fluxel_config.mesh_path
        self._mesh_path = None if mesh_path is None else str(mesh_path)
        self._manager = fluxel.FluxelManager(
            _domain(fluxel_config.domain),
            fluxel_config.root_resolution,
            n_leaf_refinement=fluxel_config.n_leaf_refinement,
            max_cells=fluxel_config.max_cells,
            periodic=fluxel_config.periodic,
        )
        self._session: fluxel.ApibmSession | None = None
        self._translation: Float3 = (0.0, 0.0, 0.0)
        self._rotation = [1.0, 0.0, 0.0, 0.0]
        self._grid_id = 0
        self._fluxel_mesh, self._grid = self._build()

    @classmethod
    def from_config(cls, config: GridfoamConfig) -> CaseMesh:
        """Build the grid described by a case configuration.

        Parameters
        ----------
        config : GridfoamConfig
            Configuration passed to the constructor.

        Returns
        -------
        CaseMesh
            Owner of the grid built from ``config``.
        """
        return cls(config)

    @property
    @override
    def grid(self) -> IGrid:
        """Current computational grid."""
        return self._grid

    @property
    @override
    def grid_id(self) -> int:
        """Identity of the current mesh snapshot.

        The mesh built with the case is ``0``. Each successful remesh
        advances this by one.
        """
        return self._grid_id

    @property
    @override
    def fluxel_mesh(self) -> fluxel.CfdAxisProjectedMesh:
        """Fluxel mesh behind the current grid."""
        return self._fluxel_mesh

    @property
    @override
    def is_dynamic(self) -> bool:
        """Whether ``fluxel.motion: dynamic`` allows :meth:`remeshed`."""
        return self._session is not None

    @property
    @override
    def mesh_path(self) -> str | None:
        """Immersed surface file, or ``None`` without a body."""
        return self._mesh_path

    @override
    def remeshed(
        self,
        target_level: int | None = None,
        refinement_regions: list[tuple[Float3, Float3, int]] | None = None,
        translation: Float3 | None = None,
        rotation_axis: fluxel.Axis | Float3 | None = None,
        rotation_angle: float | None = None,
        *,
        degrees: bool = False,
        rotation_quaternion: Sequence[float] | None = None,
        warn_outside_refinement: bool = True,
    ) -> CaseMesh:
        """Build a candidate snapshot while preserving the published grid.

        Parameters
        ----------
        target_level : int, optional
            Leaf refinement level, or the stored level when omitted.
        refinement_regions : list of (Float3, Float3, int), optional
            Replacement ``(min, max, level)`` boxes, or the stored regions
            when omitted.
        translation : Float3, optional
            Translation applied to the immersed boundary.
        rotation_axis : fluxel.Axis or Float3, optional
            Axis of a rigid rotation, used with ``rotation_angle`` unless
            a quaternion is given.
        rotation_angle : float, optional
            Rotation magnitude about ``rotation_axis``.
        degrees : bool, optional
            Interpret ``rotation_angle`` in degrees instead of radians.
        rotation_quaternion : sequence of float, optional
            Rotation quaternion used instead of the axis-angle pair.
        warn_outside_refinement : bool, optional
            Warn when the immersed surface leaves the refinement boxes.

        Returns
        -------
        CaseMesh
            Candidate mesh for field transfer and model initialization.

        Raises
        ------
        ValueError
            The mesh is not dynamic, or rotation supplies only an axis
            or only an angle.
        """
        session = self._session
        if self._motion is not MeshMotion.DYNAMIC or session is None:
            raise ValueError("remesh requires fluxel.motion: dynamic")
        if rotation_quaternion is None and (
            rotation_axis is None or rotation_angle is None
        ):
            if rotation_axis is not None or rotation_angle is not None:
                raise ValueError("rotation requires both an axis and an angle")
            quaternion = self._rotation
        elif rotation_quaternion is not None:
            quaternion = list(rotation_quaternion)
        else:
            assert rotation_axis is not None and rotation_angle is not None
            quaternion = fluxel.quaternion_from_axis_angle(
                rotation_axis, rotation_angle, degrees=degrees
            )
        # Fluxel returns independent snapshots. Always replay the complete
        # absolute pose and refinement settings from the accepted snapshot.
        # A rejected candidate may have advanced the private Rust session.
        candidate = copy(self)
        if target_level is not None:
            candidate._target_level = target_level
        if refinement_regions is not None:
            candidate._regions = list(refinement_regions)
        snapshot = session.remesh(
            target_level=candidate._target_level,
            refinement_regions=candidate._regions,
            translation=self._translation
            if translation is None
            else translation,
            rotation_quaternion=quaternion,
            warn_outside_refinement=warn_outside_refinement,
        )
        candidate._translation = session.translation
        candidate._rotation = session.rotation_quaternion
        candidate._fluxel_mesh, candidate._grid = candidate._publish(snapshot)
        candidate._grid_id += 1
        return candidate

    def _build(self) -> tuple[fluxel.CfdAxisProjectedMesh, IGrid]:
        if self._motion is MeshMotion.DYNAMIC:
            self._session = self._manager.create_axis_projected_session(
                self._mesh_path,
                self._target_level,
                self._regions,
            )
            return self._publish(self._session.mesh)
        snapshot = self._manager.build_axis_projected_mesh(
            self._mesh_path,
            self._target_level,
            self._regions,
        )
        return self._publish(snapshot)

    def _publish(
        self, snapshot: fluxel.CfdAxisProjectedMesh
    ) -> tuple[fluxel.CfdAxisProjectedMesh, IGrid]:
        grid = AxisProjectedGrid.create(
            snapshot, dtype=self._dtype, device=self._device
        ).collapse_empty_axes(self._empty)
        hanging = grid.internal.num_hanging_faces
        if hanging and not self._warned_hanging:
            entries = _uncorrected_entries(self._schemes)
            if entries:
                logger.warning(
                    "the mesh has %d faces between refinement levels, "
                    "where %s are only first-order accurate; use "
                    "'Gauss linear corrected' / 'corrected' with "
                    "nNonOrthogonalCorrectors for second order",
                    hanging,
                    ", ".join(entries),
                )
                self._warned_hanging = True
        return snapshot, grid


def _uncorrected_entries(schemes: FvSchemesConfig) -> list[str]:
    """Scheme entries that ignore the non-orthogonality of hanging faces."""
    entries = [
        f"laplacianSchemes.{key}"
        for key, selection in schemes.parsed_laplacian.items()
        if selection is not None
        and selection.scheme.sn_grad in _FIRST_ORDER_ON_HANGING_FACES
    ]
    entries.extend(
        f"snGradSchemes.{key}"
        for key, selection in schemes.parsed_sn_grad.items()
        if selection is not None
        and selection.scheme in _FIRST_ORDER_ON_HANGING_FACES
    )
    return entries


def _empty_domain_patches(config: GridfoamConfig) -> set[DomainBoundaryPatch]:
    """Domain patches that some field declares ``empty``.

    ``empty`` must be declared consistently on every field, as in
    OpenFOAM, so the union over the fields is the set of 2-D directions.
    """
    return {
        patch
        for condition in config.simulator.conditions.values()
        for boundary in condition.boundary.values()
        if boundary.type == BoundaryConditionType.EMPTY
        for patch in boundary.patches
        if isinstance(patch, DomainBoundaryPatch)
    }


def _domain(
    domain: CartesianDomainConfig | CylindricalDomainConfig,
) -> fluxel.BoundingBox | fluxel.Cylindrical:
    if isinstance(domain, CartesianDomainConfig):
        return fluxel.BoundingBox(domain.lower, domain.upper)
    return fluxel.Cylindrical(
        domain.origin,
        domain.r_min,
        domain.r_max,
        domain.theta_start,
        domain.theta_extent,
        domain.z_min,
        domain.z_max,
    )
