"""Helpers shared by the ``verifications`` and ``validations`` scripts.

The scripts run as modules from the repository root, for example
``uv run python -m verifications.analytical.poiseuille.run``, so this
module is importable as ``verifications._common``.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import fluxel
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure
from torch import Tensor

from gridfoam.boundary.conditions.basic import DirichletBC
from gridfoam.core.fields import CellField, FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.meta.config import (
    FvSchemesConfig,
    KrylovSolverConfig,
    PatchName,
)
from gridfoam.meta.enums import (
    DomainBoundaryPatch,
    PreconditionerType,
    SolverType,
)
from gridfoam.meta.field_names import VELOCITY
from gridfoam.runner import Simulation
from gridfoam.utils.dimensions import dimVolumetricFlux

type Point = tuple[float, float, float]
type Region = tuple[Point, Point, int]


def box_grid(
    resolution: tuple[int, int, int],
    upper: Point,
    *,
    lower: Point = (0.0, 0.0, 0.0),
    empty: Sequence[DomainBoundaryPatch] = (),
    target_level: int = 0,
    refinement_regions: Sequence[Region] = (),
    stl: str | None = None,
) -> IGrid:
    """Build a double-precision CPU grid on an axis-aligned box.

    Parameters
    ----------
    resolution : tuple of int
        Root cell counts ``(nx, ny, nz)``.
    upper : tuple of float
        Upper box corner.
    lower : tuple of float
        Lower box corner.
    empty : sequence of DomainBoundaryPatch
        Domain patches turned into empty patches.
    target_level : int
        Leaf refinement level passed to Fluxel.
    refinement_regions : sequence of tuple
        ``(min, max, level)`` boxes refined up to ``target_level``.
    stl : str, optional
        ASCII STL text of the immersed surfaces. ``None`` builds a grid
        with no body.

    Returns
    -------
    IGrid
        The grid, with ``empty`` patches applied when any are given.
    """
    domain = fluxel.BoundingBox(lower, upper)
    manager = fluxel.FluxelManager(domain, resolution, 0)
    with tempfile.TemporaryDirectory() as folder:
        path = None
        if stl is not None:
            path = Path(folder) / "walls.stl"
            path.write_text(stl)
        built = manager.build_axis_projected_mesh(
            mesh_path=None if path is None else str(path),
            target_level=target_level,
            refinement_regions=list(refinement_regions),
        )
    grid = AxisProjectedGrid.create(
        built, dtype=torch.float64, device=torch.device("cpu")
    )
    return grid.with_empty_patches(tuple(empty)) if empty else grid


def steady_upwind_schemes() -> FvDiscretization:
    """Return steady upwind transport with an orthogonal Laplacian.

    Returns
    -------
    FvDiscretization
        Schemes for the one-dimensional wall-law columns.
    """
    config = FvSchemesConfig.model_validate(
        {
            "ddtSchemes": {"default": "steadyState"},
            "gradSchemes": {"default": "Gauss linear"},
            "divSchemes": {"default": "Gauss upwind"},
            "laplacianSchemes": {"default": "Gauss linear orthogonal"},
            "interpolationSchemes": {"default": "linear"},
            "snGradSchemes": {"default": "orthogonal"},
        }
    )
    return FvDiscretization(config)


def pcg_dic_solver() -> KrylovSolverConfig:
    """Return a tight symmetric solver for a streamwise-velocity Laplacian.

    Returns
    -------
    KrylovSolverConfig
        PCG with DIC, absolute tolerance ``1e-10``.
    """
    return KrylovSolverConfig(
        solver=SolverType.PCG,
        preconditioner=PreconditionerType.DIC,
        tolerance=1e-10,
        relTol=0.0,
        maxIter=2000,
    )


def save_figure(
    figure: Figure, path: Path, *, bbox_inches: str | None = None
) -> None:
    """Write ``figure`` at 120 dpi to ``path`` and close it.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Finished figure.
    path : pathlib.Path
        Destination. Missing parent folders are created.
    bbox_inches : str, optional
        Passed to ``Figure.savefig``; ``"tight"`` crops to the artists.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120, bbox_inches=bbox_inches)
    plt.close(figure)


def log_slope(spacing: np.ndarray, values: Sequence[float]) -> float:
    """Return the least-squares slope of ``log(value)`` against ``log(h)``.

    Parameters
    ----------
    spacing : numpy.ndarray
        Mesh spacings or steps.
    values : sequence of float
        Positive errors, one per spacing.

    Returns
    -------
    float
        The observed order.
    """
    return float(np.polyfit(np.log(spacing), np.log(values), 1)[0])


def profile(field: CellField, axis: int = 1) -> tuple[Tensor, Tensor]:
    """Return cell coordinates along ``axis`` and values ordered by them.

    Parameters
    ----------
    field : CellField
        Field on a one-cell-wide column.
    axis : int
        Coordinate direction to order by.

    Returns
    -------
    tuple of Tensor
        Sorted coordinates and the matching cell values.
    """
    centers = field.grid.cell_centers
    order = torch.argsort(centers[:, axis])
    return centers[order, axis], field.data[order]


def unit_x_flux(grid: IGrid) -> FaceField:
    """Return the face flux of the uniform velocity ``(1, 0, 0)``.

    Parameters
    ----------
    grid : IGrid
        Grid of the flux.

    Returns
    -------
    FaceField
        ``S_f . (1, 0, 0)`` on every face.
    """
    phi = FaceField.zeros(grid, dimVolumetricFlux).with_single(
        grid.internal.Sf_s[:, 0]
    )
    for kind, side in grid.boundary_keys:
        phi = phi.with_boundary_side(
            kind, side, grid.boundary_Sf(kind, side)[:, 0]
        )
    return phi


def set_velocity_patches(
    case: Simulation, values: Mapping[PatchName, Tensor]
) -> None:
    """Fix the velocity on ``values`` patches and restart the initial flow.

    Parameters
    ----------
    case : Simulation
        Simulation before its first solve.
    values : mapping of PatchName to Tensor
        Face velocities, ``(num_faces, 3)`` per patch.
    """
    velocity = case.fields[VELOCITY]
    assert velocity.boundary is not None
    patches = dict(velocity.boundary.patches)
    patches.update({name: DirichletBC(value) for name, value in values.items()})
    case.state = case.state.with_fields(
        {VELOCITY: velocity.with_boundary_conditions(patches)}
    ).with_initial_flow(case.pressure_name)
