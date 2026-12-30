"""Build and remesh the case grid from the Fluxel configuration."""

from __future__ import annotations

import logging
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
from gridfoam.runner.interfaces import IMeshBuilder, RemeshRequest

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
            n_cells_between_levels=fluxel_config.n_cells_between_levels,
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
    def remeshed(self, request: RemeshRequest) -> CaseMesh:
        """Build a candidate snapshot while preserving the published grid.

        Parameters
        ----------
        request : RemeshRequest
            Absolute pose and refinement changes.

        Returns
        -------
        CaseMesh
            Candidate mesh for field transfer and model initialization.
        """
        session = self._session
        if self._motion is not MeshMotion.DYNAMIC or session is None:
            raise ValueError("remesh requires fluxel.motion: dynamic")
        # Fluxel returns independent snapshots. Always replay the complete
        # absolute pose and refinement settings from the accepted snapshot.
        # A rejected candidate may have advanced the private Rust session.
        candidate = copy(self)
        if request.target_level is not None:
            candidate._target_level = request.target_level
        if request.refinement_regions is not None:
            candidate._regions = list(request.refinement_regions)
        if request.translation is not None:
            candidate._translation = request.translation
        if request.rotation_quaternion is not None:
            candidate._rotation = list(request.rotation_quaternion)
        snapshot = session.remesh(
            target_level=candidate._target_level,
            refinement_regions=candidate._regions,
            translation=candidate._translation,
            rotation_quaternion=candidate._rotation,
            warn_outside_refinement=request.warn_outside_refinement,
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
