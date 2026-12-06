"""Write a new equation: a manufactured Poisson problem.

Interface implemented
    :class:`~gridfoam.equation.interfaces.IEquation` (``PoissonEquation``).

Where it plugs in
    The equation layer. :class:`~gridfoam.equation.weighted.WeightedEquation`
    weights the named terms the equation assembles and sums them into one
    matrix; the solver comes from ``fvSolution`` through
    :func:`~gridfoam.linalg.solve.make_solver`. ``Runner`` is not used: the
    YAML case only supplies the mesh, schemes, boundary conditions,
    diffusivity and solver entry.

What it computes
    ``-laplacian(gamma, psi) = gamma * 2 pi^2 sin(pi x) sin(pi y)`` on the
    unit square, whose cell values are ``sin(pi x) sin(pi y)``. The
    spanwise direction is empty. ``main`` also writes a PNG of the field
    and centreline, and a VTK collection of ``psi``, ``psi_exact`` and
    ``error``.

Run from the repository root:

    uv run python -m examples.extending.custom_equation.run
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import yaml
from matplotlib.tri import Triangulation

from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.equation.context import TimeLevel
from gridfoam.equation.interfaces import IEquation
from gridfoam.equation.weighted import WeightedEquation
from gridfoam.fv import FvDiscretization
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.io import (
    export_snapshots,
    start_snapshot_series,
    write_field_snapshot,
    write_fluxel_mesh_snapshot,
)
from gridfoam.linalg.interfaces import ILinearSolver
from gridfoam.linalg.solve import make_solver
from gridfoam.meta.config import (
    ConstantDiffusivity,
    GridfoamConfig,
    ScalarTransportConfig,
)
from gridfoam.meta.enums import (
    DomainBoundaryPatch,
)
from gridfoam.meta.field_names import field_name
from gridfoam.meta.term_names import (
    TermName,
    UserEquationName,
    laplacian_name,
    source_name,
)
from gridfoam.runner import CaseMesh
from gridfoam.runner.fields import create_fields

_CASE = Path(__file__).parent / "case.yaml"
_EMPTY = (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS)

_STEADY = TimeLevel()


class PoissonEquation(IEquation):
    """``-laplacian(gamma, psi) = gamma * 2 pi^2 sin(pi x) sin(pi y)``.

    ``gamma`` and the unknown's name come from the case equation.
    The right-hand side is manufactured so the solution is
    ``sin(pi x) sin(pi y)`` for any positive ``gamma``.
    """

    def __init__(
        self, scheme: IDiscretization, spec: ScalarTransportConfig
    ) -> None:
        diffusivity = spec.diffusivity
        if spec.flux is not None or spec.is_transient or spec.source != 0.0:
            raise ValueError(
                f"{spec.name} must be steady, without a flux or a "
                "uniform source"
            )
        if not isinstance(diffusivity, ConstantDiffusivity):
            raise ValueError(f"{spec.name} needs a constant diffusivity")
        self.scheme = scheme
        self.spec = spec
        self.diffusivity = diffusivity.value

    @property
    def name(self) -> UserEquationName:
        """Configuration name used to select operator weights."""
        return UserEquationName(self.spec.name)

    def correct(self, field: CellField) -> CellField:
        """Evaluate local boundary conditions.

        Parameters
        ----------
        field : CellField
            Unknown whose Dirichlet and empty patches are evaluated.

        Returns
        -------
        CellField
            Field with local boundaries evaluated.
        """
        return correct_boundary(field)

    def assemble(
        self, field: CellField, time: TimeLevel = _STEADY
    ) -> dict[TermName, FvMatrix]:
        """Assemble ``-laplacian(gamma, psi)`` and the manufactured source.

        Parameters
        ----------
        field : CellField
            Scalar unknown named by this equation's configuration.
        time : TimeLevel, optional
            Ignored. This equation is steady.

        Returns
        -------
        dict of TermName to FvMatrix
            Unweighted Laplacian and source matrices.

        Raises
        ------
        ValueError
            A time derivative was requested, or ``field`` is not the
            configured scalar unknown.
        """
        if time.dt is not None:
            raise ValueError(f"{self.spec.name} has no time derivative")
        label = field_name(self.spec.field)
        if field.name != label:
            raise ValueError(
                f"{self.spec.name} solves {label}, got {field.name}"
            )
        if field.component_shape != ():
            raise ValueError(f"{label} must be a scalar")
        centres = field.grid.cell_centers
        sine = torch.sin(math.pi * centres[:, 0]) * torch.sin(
            math.pi * centres[:, 1]
        )
        density = self.diffusivity * (2.0 * math.pi**2) * sine
        source = FvMatrix.zeros(field.grid, ()).add_source(
            density * field.grid.cell_volumes
        )
        return {
            laplacian_name(label): -self.scheme.fvm.laplacian(
                self.diffusivity, field
            ),
            source_name(label): source,
        }


def assemble_solver(config: GridfoamConfig, field: str) -> ILinearSolver:
    """Build the ``fvSolution`` solver selected for ``field``.

    Parameters
    ----------
    config : GridfoamConfig
        Case whose ``fvSolution.solvers`` entry is used.
    field : str
        Unknown name, for example ``psi``.

    Returns
    -------
    ILinearSolver
        Solver constructed by :func:`make_solver`.
    """
    return make_solver(config.simulator.fv_solution.solver(field))


def _equation_spec(config: GridfoamConfig) -> ScalarTransportConfig:
    """Return the single steady scalar equation declared in the case."""
    equations = config.simulator.equations
    if len(equations) != 1:
        raise ValueError("this example solves one configured equation")
    return equations[0]


def _grid(config: GridfoamConfig) -> tuple[CaseMesh, IGrid]:
    """Build the case mesh and drop the area of the empty direction.

    Parameters
    ----------
    config : GridfoamConfig
        Case that describes the Fluxel mesh.

    Returns
    -------
    mesh : CaseMesh
        Mesh owner. Its Fluxel snapshot is the VTK geometry.
    grid : IGrid
        Grid used by the fields, with the empty-direction areas removed.
    """
    mesh = CaseMesh.from_config(config)
    return mesh, mesh.grid.with_empty_patches(_EMPTY)


def _manufactured(grid: IGrid) -> torch.Tensor:
    """Return ``sin(pi x) sin(pi y)`` at the cell centres."""
    centres = grid.cell_centers
    return torch.sin(math.pi * centres[:, 0]) * torch.sin(
        math.pi * centres[:, 1]
    )


def _write_vtk(
    config: GridfoamConfig,
    mesh: CaseMesh,
    psi: CellField,
    values: torch.Tensor,
    exact: torch.Tensor,
) -> Path:
    """Write ``psi``, ``psi_exact`` and ``error``, then build the VTK files.

    Parameters
    ----------
    config : GridfoamConfig
        Case whose ``control.output`` names the destination.
    mesh : CaseMesh
        Owner of the Fluxel geometry saved beside the fields.
    psi : CellField
        Unknown used as the template for the saved fields.
    values : Tensor
        Solved cell values.
    exact : Tensor
        Manufactured cell values.

    Returns
    -------
    Path
        Cell collection that points at the written ``.vtu`` file.
    """
    output = config.simulator.control.output
    solved = psi.with_data(values)
    fields = {
        psi.name: solved,
        field_name("psi_exact"): CellField(
            psi.grid, exact, psi.dimension, name=field_name("psi_exact")
        ),
        field_name("error"): CellField(
            psi.grid,
            (values - exact).abs(),
            psi.dimension,
            name=field_name("error"),
        ),
    }
    start_snapshot_series(output)
    write_fluxel_mesh_snapshot(output, mesh.fluxel_mesh, mesh.grid_id)
    write_field_snapshot(output, fields, 0, 0.0, grid_id=mesh.grid_id)
    cells, _faces = export_snapshots(output)
    return cells


def _write_plot(grid: IGrid, values: torch.Tensor, path: Path) -> None:
    """Write the field and the centreline nearest ``y = 0.5``.

    Parameters
    ----------
    grid : IGrid
        Grid whose cell centres locate the samples.
    values : Tensor
        Solved cell values.
    path : Path
        Destination PNG.
    """
    centres = grid.cell_centers.detach().cpu()
    numerical = values.detach().cpu()
    x_coord = centres[:, 0]
    y_coord = centres[:, 1]
    target = y_coord[torch.argmin((y_coord - 0.5).abs())]
    row = torch.isclose(y_coord, target)
    order = torch.argsort(x_coord[row])
    x_line = torch.linspace(0.0, 1.0, 200)
    sine = torch.sin(math.pi * x_line)
    exact_line = sine * math.sin(math.pi * float(target))

    figure, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))
    image = axes[0].tripcolor(
        Triangulation(x_coord.numpy(), y_coord.numpy()),
        numerical.numpy(),
        shading="gouraud",
        cmap="viridis",
    )
    axes[0].set_aspect("equal")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].set_title("psi")
    figure.colorbar(image, ax=axes[0], fraction=0.046, pad=0.04)
    axes[1].plot(
        x_line.numpy(),
        exact_line.numpy(),
        color="black",
        linewidth=1.5,
        label="exact",
    )
    axes[1].plot(
        x_coord[row][order].numpy(),
        numerical[row][order].numpy(),
        marker="o",
        linestyle="none",
        label="numerical",
    )
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("psi")
    axes[1].set_title(f"centreline y = {float(target):.3f}")
    axes[1].legend(loc="best")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)


@dataclass(frozen=True)
class PoissonSummary:
    """Outcome of one Poisson solve.

    Attributes
    ----------
    max_error : float
        Largest cell deviation from ``sin(pi x) sin(pi y)``.
    residual : float
        Final linear-solver residual.
    iterations : int
        Linear-solver iterations.
    cells : Path
        VTK cell collection of ``psi``, ``psi_exact`` and ``error``.
    """

    max_error: float
    residual: float
    iterations: int
    cells: Path


def run(
    output_dir: Path, *, resolution: int = 16, plot: bool = False
) -> PoissonSummary:
    """Read the case, assemble the equation and solver, and solve ``psi``.

    Parameters
    ----------
    output_dir : Path
        Directory of the VTK files and, with ``plot``, ``solution.png``.
    resolution : int, optional
        Cells along each side of the unit square.
    plot : bool, optional
        Also write the field and centreline as a PNG.

    Returns
    -------
    PoissonSummary
        Error against the manufactured solution and solver statistics.

    Raises
    ------
    RuntimeError
        The linear solver does not converge.
    """
    data = yaml.safe_load(_CASE.read_text())
    data["fluxel"]["root_resolution"] = [resolution, resolution, 1]
    data["simulator"]["control"]["output"]["output_dir"] = str(output_dir)
    config = GridfoamConfig.model_validate(data)
    spec = _equation_spec(config)
    mesh, grid = _grid(config)
    psi = create_fields(grid, config.simulator.conditions)[
        field_name(spec.field)
    ]
    equation = PoissonEquation(
        FvDiscretization(config.simulator.fv_schemes), spec
    )
    matrix = WeightedEquation(equation).matrix(psi)
    solver = assemble_solver(config, spec.field)
    values, performance = solver.solve(matrix, psi.data)
    if not performance.converged:
        raise RuntimeError(
            f"{spec.field} did not converge: "
            f"residual {performance.final_residual:.3e}"
        )
    exact = _manufactured(grid)
    cells = _write_vtk(config, mesh, psi, values, exact)
    if plot:
        _write_plot(grid, values, output_dir / "solution.png")
    return PoissonSummary(
        float((values - exact).abs().max()),
        float(performance.final_residual),
        performance.n_iterations,
        cells,
    )


def main() -> None:
    """Solve on a 33 x 33 grid and print the error.

    Raises
    ------
    SystemExit
        The solution leaves the manufactured sine.
    """
    summary = run(Path(__file__).parent / "outputs", resolution=33, plot=True)
    print(summary)
    if summary.max_error > 1.0e-2:
        raise SystemExit("Poisson solution left the manufactured sine")


if __name__ == "__main__":
    main()
