# ruff: noqa: E402
"""Manufactured Poisson convergence against leaf refinement."""

from __future__ import annotations

import argparse
import csv
import gc
import logging
import sys
from math import pi
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import yaml

_ROOT = str(Path(__file__).resolve().parents[3])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from experiments.operator.fields import cell_field
from jinja2 import Template
from pydantic import BaseModel

from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.io import (
    export_snapshots,
    start_snapshot_series,
    write_field_snapshot,
    write_pvd,
)
from gridfoam.linalg.solve import solve
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.field_names import PRESSURE, FieldName
from gridfoam.runner.mesh import CaseMesh

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_TEMPLATE_PATH = SCRIPT_DIR / "config.j2"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs"
LOG_FILE_NAME = "poisson.log"
METRICS_CSV_NAME = "convergence_metrics.csv"
CONVERGENCE_PLOT_NAME = "linf_vs_dx.png"
DEFAULT_N_LEAF_REFINEMENTS = (1, 2, 3, 4, 5)

logger = logging.getLogger(__name__)


class PoissonMetrics(BaseModel, frozen=True):
    """One row of the convergence table."""

    n_leaf_refinement: int
    dx: float
    linf: float


def configure_run_logger(log_file: Path) -> None:
    """Log to stdout and ``log_file``."""
    formatter = logging.Formatter("%(message)s")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


def load_config(n_leaf_refinement: int) -> GridfoamConfig:
    """Render ``config.j2`` for one leaf-refinement level.

    Parameters
    ----------
    n_leaf_refinement : int
        Value substituted into the template.

    Returns
    -------
    GridfoamConfig
        Validated case.
    """
    template = Template(CONFIG_TEMPLATE_PATH.read_text())
    rendered = template.render(n_leaf_refinement=n_leaf_refinement)
    return GridfoamConfig.model_validate(yaml.safe_load(rendered))


def p_exact(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Analytical solution with homogeneous Dirichlet walls.

    ``p = sin(pi/2 (x+1)) sin(pi/2 (y+1)) sin(pi/2 (z+1))`` on ``[-1, 1]^3``.

    Parameters
    ----------
    x, y, z : torch.Tensor
        Cell-centre coordinates.

    Returns
    -------
    torch.Tensor
        Analytical pressure.
    """

    def theta(coord: torch.Tensor) -> torch.Tensor:
        return 0.5 * pi * (coord + 1.0)

    return torch.sin(theta(x)) * torch.sin(theta(y)) * torch.sin(theta(z))


def source_term(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """Right-hand side of ``laplacian(p) = source``.

    ``source = -(3 pi^2 / 4) p_exact``.

    Parameters
    ----------
    x, y, z : torch.Tensor
        Cell-centre coordinates.

    Returns
    -------
    torch.Tensor
        Cell source density.
    """
    return -(3.0 * pi * pi / 4.0) * p_exact(x, y, z)


def characteristic_cell_size(mesh: IGrid) -> float:
    """Return the finest cell spacing as ``min(V)^{1/3}``.

    Parameters
    ----------
    mesh : IGrid
        IGrid whose cells may have different sizes.

    Returns
    -------
    float
        Characteristic spacing of the smallest cell.
    """
    return float(mesh.cell_volumes.min().pow(1.0 / 3.0))


def solve_poisson_case(
    n_leaf_refinement: int,
    *,
    output_dir: Path,
    save_vtu: bool,
) -> PoissonMetrics:
    """Solve one manufactured Poisson problem.

    Parameters
    ----------
    n_leaf_refinement : int
        Uniform leaf-refinement level passed to ``config.j2``.
    output_dir : Path
        Directory for optional VTU output.
    save_vtu : bool
        Whether to export a VTU file for this level.

    Returns
    -------
    PoissonMetrics
        Finest spacing and the L-infinity error.
    """
    config = load_config(n_leaf_refinement)
    output = config.simulator.control.output.model_copy(
        update={"output_dir": output_dir / f"n_leaf_{n_leaf_refinement}"}
    )
    control = config.simulator.control.model_copy(update={"output": output})
    config = config.model_copy(
        update={
            "simulator": config.simulator.model_copy(
                update={"control": control}
            )
        }
    )
    mesh = CaseMesh.from_config(config).grid
    pressure = correct_boundary(
        cell_field(mesh, PRESSURE, config.simulator.conditions["p"])
    )
    centers = mesh.cell_centers
    x, y, z = centers.unbind(dim=-1)
    source = source_term(x, y, z) * mesh.cell_volumes
    matrix = FvDiscretization(config.simulator.fv_schemes).fvm.laplacian(
        1.0, pressure
    )
    solved, _performance = solve(
        matrix.add_source(source),
        config.simulator.fv_solution.solver("p"),
        pressure.data,
    )
    reference = p_exact(x, y, z)
    linf = (solved - reference).abs().max().item()

    if save_vtu:
        start_snapshot_series(output)
        write_field_snapshot(
            output,
            {
                PRESSURE: pressure.with_data(solved),
                FieldName("p_exact"): CellField(
                    mesh,
                    reference,
                    pressure.dimension,
                    name=FieldName("p_exact"),
                ),
                FieldName("diff"): CellField(
                    mesh,
                    (solved - reference).abs(),
                    pressure.dimension,
                    name=FieldName("diff"),
                ),
            },
            n_leaf_refinement,
            float(n_leaf_refinement),
            grid_id=0,
        )
        export_snapshots(output)

    metrics = PoissonMetrics(
        n_leaf_refinement=n_leaf_refinement,
        dx=characteristic_cell_size(mesh),
        linf=linf,
    )
    logger.info(
        "n_leaf_refinement=%d dx=%.4e Linf=%.4e",
        metrics.n_leaf_refinement,
        metrics.dx,
        metrics.linf,
    )
    if mesh.device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return metrics


def write_metrics_csv(metrics: list[PoissonMetrics], csv_path: Path) -> None:
    """Write ``n_leaf_refinement``, ``dx`` and ``linf``.

    Parameters
    ----------
    metrics : list of PoissonMetrics
        One row per refinement level.
    csv_path : Path
        Destination CSV.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["n_leaf_refinement", "dx", "linf"],
        )
        writer.writeheader()
        for row in metrics:
            writer.writerow(row.model_dump())


def plot_linf_vs_dx(metrics: list[PoissonMetrics], plot_path: Path) -> None:
    """Plot L-infinity error against cell size, with a second-order line.

    Parameters
    ----------
    metrics : list of PoissonMetrics
        Convergence samples.
    plot_path : Path
        Destination PNG.
    """
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(metrics, key=lambda row: row.dx, reverse=True)
    dx = [row.dx for row in ordered]
    linf = [row.linf for row in ordered]
    dx_ref = ordered[-1].dx
    linf_ref = ordered[-1].linf
    reference = [linf_ref * (mesh_dx / dx_ref) ** 2 for mesh_dx in dx]

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.loglog(dx, linf, marker="o", linewidth=1.5, label="numerical")
    ax.loglog(dx, reference, linestyle="--", linewidth=1.5, label="2nd order")
    ax.set_xlabel("dx")
    ax.set_ylabel("L-infinity error")
    ax.set_title("Poisson solver convergence")
    ax.legend()
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse the refinement sweep and output options."""
    parser = argparse.ArgumentParser(
        description=(
            "Solve a manufactured Poisson problem while sweeping "
            "n_leaf_refinement and record convergence metrics."
        )
    )
    parser.add_argument(
        "--n-leaf-refinements",
        type=int,
        nargs="+",
        default=list(DEFAULT_N_LEAF_REFINEMENTS),
        help=(
            "Uniform leaf-refinement levels to evaluate. "
            f"Default: {list(DEFAULT_N_LEAF_REFINEMENTS)}"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=(
            "Directory for metrics, plots, and VTU files. "
            f"Default: {DEFAULT_OUTPUT_DIR}"
        ),
    )
    parser.add_argument(
        "--save-vtu",
        action="store_true",
        help="Export VTU files for each refinement level.",
    )
    return parser.parse_args()


def main() -> None:
    """Sweep leaf refinement and write the convergence CSV and plot."""
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_run_logger(output_dir / LOG_FILE_NAME)

    metrics: list[PoissonMetrics] = []
    written: list[tuple[float, str]] = []
    for n_leaf_refinement in args.n_leaf_refinements:
        metrics.append(
            solve_poisson_case(
                n_leaf_refinement,
                output_dir=output_dir,
                save_vtu=args.save_vtu,
            )
        )
        if args.save_vtu:
            relative = (
                f"n_leaf_{n_leaf_refinement}"
                f"/poisson_{n_leaf_refinement:06d}.vtu"
            )
            written.append((float(n_leaf_refinement), relative))
    if written:
        write_pvd(output_dir / "poisson.pvd", written)

    metrics_csv = output_dir / METRICS_CSV_NAME
    convergence_plot = output_dir / CONVERGENCE_PLOT_NAME
    write_metrics_csv(metrics, metrics_csv)
    plot_linf_vs_dx(metrics, convergence_plot)
    logger.info("Wrote metrics to %s", metrics_csv)
    logger.info("Wrote plot to %s", convergence_plot)


if __name__ == "__main__":
    main()
