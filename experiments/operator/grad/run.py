# ruff: noqa: E402
"""Compare ``fvc::grad`` with manufactured scalar fields."""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from pathlib import Path

import torch

_ROOT = str(Path(__file__).resolve().parents[3])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from experiments.operator.fields import cell_field

from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.fv.operators.grad import grad
from gridfoam.io import (
    export_snapshots,
    start_snapshot_series,
    write_field_snapshot,
)
from gridfoam.io.paths import time_vtu_path
from gridfoam.meta.config import OutputConfig, load_config
from gridfoam.meta.enums import GradScheme
from gridfoam.meta.field_names import PRESSURE, FieldName
from gridfoam.runner.mesh import CaseMesh
from gridfoam.utils.dimensions import dimLength

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SCRIPT_DIR / "config.yaml"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs"
LOG_FILE_NAME = "grad.log"
RADIAL_EPS = 1.0e-12

logger = logging.getLogger("gridfoam.experiments.operator.grad")

FieldFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
GradFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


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


def p_linear(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """``p = x + y + z``."""
    return x + y + z


def grad_linear(
    _x: torch.Tensor, _y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """Gradient of ``p_linear``."""
    return torch.stack(
        [torch.ones_like(z), torch.ones_like(z), torch.ones_like(z)],
        dim=1,
    )


def p_quadratic_z(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """``p = (z - 2)^2``."""
    del x, y
    return (z - 2.0) ** 2


def grad_quadratic_z(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """Gradient of ``p_quadratic_z``."""
    return torch.stack(
        [torch.zeros_like(x), torch.zeros_like(y), 2.0 * (z - 2.0)],
        dim=1,
    )


def p_radial(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """``p = |r|``."""
    return torch.sqrt(x * x + y * y + z * z)


def grad_radial(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """Gradient of ``p_radial``."""
    radius = torch.sqrt(x * x + y * y + z * z).clamp(min=RADIAL_EPS)
    return torch.stack([x / radius, y / radius, z / radius], dim=1)


CASES: dict[str, tuple[FieldFn, GradFn]] = {
    "linear": (p_linear, grad_linear),
    "quadratic_z": (p_quadratic_z, grad_quadratic_z),
    "radial": (p_radial, grad_radial),
}

# File stems match experiments/operator/grad/plot.py.
GRAD_SCHEMES = (
    ("linear", GradScheme.GAUSS_LINEAR),
    ("leastsquare", GradScheme.LEAST_SQUARES),
)


def compute_grad_errors(
    grad_num: torch.Tensor, grad_ref: torch.Tensor
) -> dict[str, float]:
    """Return L2 and L-infinity norms of ``grad_num - grad_ref``.

    Parameters
    ----------
    grad_num : torch.Tensor
        Numerical gradient, shape ``(cells, 3)``.
    grad_ref : torch.Tensor
        Analytical gradient, shape ``(cells, 3)``.

    Returns
    -------
    dict
        ``l2`` and ``linf``.
    """
    diff = grad_num - grad_ref
    return {
        "l2": torch.linalg.vector_norm(diff).item(),
        "linf": diff.abs().max().item(),
    }


def run_case(
    mesh: IGrid,
    base: CellField,
    case_name: str,
    p_fn: FieldFn,
    grad_fn: GradFn,
    scheme_name: str,
    scheme: GradScheme,
    *,
    output: OutputConfig,
    index: int,
) -> dict[str, float]:
    """Evaluate one field and save its arrays for the final VTK conversion.

    Walls stay ``zeroGradient``, so the boundary face value is the owner
    cell rather than the analytical boundary value.

    Parameters
    ----------
    mesh : IGrid
        Background mesh.
    base : CellField
        Pressure field supplying the wall conditions.
    case_name : str
        Manufactured-solution name.
    p_fn : FieldFn
        Analytical scalar field.
    grad_fn : GradFn
        Analytical gradient.
    scheme_name : str
        File stem used by ``plot.py``.
    scheme : GradScheme
        ``fvc::grad`` scheme.
    output : OutputConfig
        Snapshot and VTK output locations.
    index : int
        Sample index in the combined manufactured-field series.

    Returns
    -------
    dict
        Gradient error norms.
    """
    centers = mesh.cell_centers
    x, y, z = centers.unbind(dim=-1)
    pressure = correct_boundary(base.with_data(p_fn(x, y, z)))
    grad_ref = grad_fn(x, y, z)
    grad_num = grad(pressure, scheme)
    grad_err = torch.linalg.vector_norm(grad_num - grad_ref, dim=-1)
    errors = compute_grad_errors(grad_num, grad_ref)
    destination = time_vtu_path(output, index)
    dimension = pressure.dimension / dimLength
    write_field_snapshot(
        output,
        {
            PRESSURE: pressure,
            FieldName("grad_p"): CellField(
                mesh, grad_num, dimension, name=FieldName("grad_p")
            ),
            FieldName("grad_p_exact"): CellField(
                mesh, grad_ref, dimension, name=FieldName("grad_p_exact")
            ),
            FieldName("grad_err"): CellField(
                mesh, grad_err, dimension, name=FieldName("grad_err")
            ),
        },
        index,
        float(index),
        grid_id=0,
    )
    logger.info(
        "case=%s scheme=%s cells=%d L2=%.4e Linf=%.4e -> %s",
        case_name,
        scheme.value,
        mesh.num_cells,
        errors["l2"],
        errors["linf"],
        destination,
    )
    return errors


def main() -> None:
    """Write one VTU file for each manufactured field and gradient scheme."""
    output_dir = DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_run_logger(output_dir / LOG_FILE_NAME)
    config = load_config(CONFIG_PATH)
    mesh = CaseMesh.from_config(config).grid
    base = cell_field(mesh, PRESSURE, config.simulator.conditions["p"])
    output = config.simulator.control.output
    start_snapshot_series(output)
    index = 0
    for case_name, (p_fn, grad_fn) in CASES.items():
        for scheme_name, scheme in GRAD_SCHEMES:
            run_case(
                mesh,
                base,
                case_name,
                p_fn,
                grad_fn,
                scheme_name,
                scheme,
                output=output,
                index=index,
            )
            index += 1
    export_snapshots(output)


if __name__ == "__main__":
    main()
