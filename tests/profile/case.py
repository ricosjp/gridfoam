"""Shared motorBike configuration and workload for benchmarks and profiles."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import yaml

from gridfoam.meta.config import GridfoamConfig
from gridfoam.runner._loader import load_case as validate_case

PROFILE_DIR = Path(__file__).resolve().parent
REPO_DIR = PROFILE_DIR.parents[1]
DEFAULT_CONFIG = PROFILE_DIR / "data" / "config.yaml"
TIMING_SCOPE = "mesh + initialization + fixed SIMPLE iterations"

type Resolution = tuple[int, int, int]


def positive_int(value: str) -> int:
    """Parse a positive integer command-line value.

    Parameters
    ----------
    value : str
        Text to parse.

    Returns
    -------
    int
        Parsed value, at least one.

    Raises
    ------
    argparse.ArgumentTypeError
        The text is not an integer or is smaller than one.
    """
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not an integer: {value!r}") from exc
    if result < 1:
        raise argparse.ArgumentTypeError(
            f"expected a positive integer: {value}"
        )
    return result


def parse_resolution(value: str) -> Resolution:
    """Parse a root resolution such as ``"5,2,2"`` or ``"5 2 2"``.

    Parameters
    ----------
    value : str
        Three positive integers separated by commas or whitespace.

    Returns
    -------
    tuple of int
        Cells along x, y and z.

    Raises
    ------
    argparse.ArgumentTypeError
        The text does not hold exactly three positive integers.
    """
    try:
        parts = tuple(int(part) for part in value.replace(",", " ").split())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"use three positive integers: {value!r}"
        ) from exc
    if len(parts) != 3 or min(parts) < 1:
        raise argparse.ArgumentTypeError(
            f"use three positive integers: {value!r}"
        )
    nx, ny, nz = parts
    return nx, ny, nz


def resolution_label(resolution: Resolution) -> str:
    """Format a resolution as ``"5x2x2"``.

    Parameters
    ----------
    resolution : tuple of int
        Cells along x, y and z.

    Returns
    -------
    str
        Resolution joined by ``x``.
    """
    return "x".join(str(n) for n in resolution)


def add_case_arguments(
    parser: argparse.ArgumentParser, *, multiple_resolutions: bool = False
) -> None:
    """Add the options that select the shared motorBike workload.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to extend.
    multiple_resolutions : bool, optional
        Make ``--resolution`` repeatable and collect a list.
    """
    parser.add_argument(
        "--case-config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="gridfoam YAML case (default: tests/profile/data/config.yaml)",
    )
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument(
        "--steps", type=positive_int, help="fixed number of SIMPLE iterations"
    )
    duration.add_argument("--end-time", type=float, help="override endTime")
    parser.add_argument(
        "--cpu-threads", type=positive_int, help="torch CPU threads"
    )
    parser.add_argument(
        "--resolution",
        type=parse_resolution,
        action="append" if multiple_resolutions else "store",
        help='root resolution, e.g. "10,4,4"',
    )


def case_arguments(args: argparse.Namespace) -> list[str]:
    """Forward the shared case options to a pytest subprocess.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed options from :func:`add_case_arguments`; ``--resolution``
        is not forwarded.

    Returns
    -------
    list of str
        Pytest command-line options.
    """
    command = ["--case-config", str(Path(args.case_config).resolve())]
    for option in ("steps", "end_time", "cpu_threads"):
        value = getattr(args, option)
        if value is not None:
            command.extend(["--" + option.replace("_", "-"), str(value)])
    return command


def available_devices(requested: list[str]) -> list[str]:
    """Drop CUDA when it is unavailable and other devices remain.

    Parameters
    ----------
    requested : list of str
        Requested devices, ``"cpu"`` and/or ``"cuda"``.

    Returns
    -------
    list of str
        Unique requested devices that can run, in request order.

    Raises
    ------
    RuntimeError
        Only CUDA was requested and it is unavailable.
    """
    devices = list(dict.fromkeys(requested))
    if "cuda" in devices and not torch.cuda.is_available():
        if devices == ["cuda"]:
            raise RuntimeError("CUDA was requested but is not available")
        print("CUDA is unavailable; continuing without cuda.", flush=True)
        devices.remove("cuda")
    return devices


def configure_device(device: str, cpu_threads: int | None) -> None:
    """Set torch CPU threads and initialize CUDA before measurement.

    Parameters
    ----------
    device : str
        ``"cpu"`` or ``"cuda"``.
    cpu_threads : int or None
        Torch intra-op threads, or the torch default when ``None``.

    Raises
    ------
    RuntimeError
        CUDA was requested but is not available.
    """
    if cpu_threads is not None:
        torch.set_num_threads(cpu_threads)
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        torch.cuda.init()


def synchronize(device: str) -> None:
    """Wait for queued CUDA work so timers cover finished kernels.

    Parameters
    ----------
    device : str
        ``"cpu"`` or ``"cuda"``; CPU needs no synchronization.
    """
    if device == "cuda":
        torch.cuda.synchronize()


def load_case(
    path: Path,
    device: str,
    resolution: Resolution | None = None,
    steps: int | None = None,
    end_time: float | None = None,
) -> GridfoamConfig:
    """Load the YAML case and apply in-memory overrides.

    The YAML file is never rewritten. ``mesh_path`` is resolved against
    the repository root so the case runs from any working directory.

    Parameters
    ----------
    path : Path
        gridfoam YAML case.
    device : str
        ``"cpu"`` or ``"cuda"``.
    resolution : tuple of int, optional
        Replacement ``fluxel.root_resolution``.
    steps : int, optional
        Number of steps; sets ``endTime = steps * deltaT``.
    end_time : float, optional
        Replacement ``endTime``. Exclusive with ``steps``.

    Returns
    -------
    GridfoamConfig
        Validated case.

    Raises
    ------
    ValueError
        Both ``steps`` and ``end_time`` are given, the case has no step,
        or SIMPLE is used without ``deltaT 1`` and an integer endTime.
    """
    if steps is not None and end_time is not None:
        raise ValueError("steps and end_time are mutually exclusive")
    data = yaml.safe_load(Path(path).read_text())
    data["simulator"]["device"] = device
    fluxel = data["fluxel"]
    mesh_path = fluxel.get("mesh_path")
    if mesh_path and not Path(mesh_path).is_absolute():
        fluxel["mesh_path"] = str(REPO_DIR / mesh_path)
    if resolution is not None:
        fluxel["root_resolution"] = list(resolution)
    control = data["simulator"]["control"]
    if steps is not None:
        control["endTime"] = steps * control["deltaT"]
    elif end_time is not None:
        control["endTime"] = end_time
    config = validate_case(GridfoamConfig.model_validate(data))
    if config.simulator.control.n_steps < 1:
        raise ValueError("the case must contain at least one step")
    return config


def config_payload(config: GridfoamConfig) -> dict:
    """JSON-ready case data, including physical dimensions.

    ``model_dump`` cannot encode a ``PhlowerDimensionTensor``; each field
    dimension is stored with ``to_dict``.

    Parameters
    ----------
    config : GridfoamConfig
        Validated case.

    Returns
    -------
    dict
        Case data that :func:`json.dumps` can encode.
    """
    data = config.model_dump(
        mode="json", by_alias=True, exclude={"simulator": {"conditions"}}
    )
    data["simulator"]["conditions"] = {
        name: {
            **condition.model_dump(
                mode="json", by_alias=True, exclude={"dimension"}
            ),
            "dimension": condition.dimension.to_dict(),
        }
        for name, condition in config.simulator.conditions.items()
    }
    return data


def config_id(config: GridfoamConfig) -> str:
    """Stable identifier of a case, ignoring the output directory.

    Parameters
    ----------
    config : GridfoamConfig
        Validated case.

    Returns
    -------
    str
        First 16 hex characters of the SHA-256 of the case payload.
    """
    data = config_payload(config)
    data["simulator"]["control"].pop("output", None)
    # The same checkout can live at different absolute paths.
    mesh = data["fluxel"].get("mesh_path")
    if mesh:
        with Path(mesh).open("rb") as stream:
            data["fluxel"]["mesh_path"] = hashlib.file_digest(
                stream, "sha256"
            ).hexdigest()
    encoded = json.dumps(data, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


@dataclass(frozen=True)
class CaseResult:
    """Timings and environment of one measured workload.

    Attributes
    ----------
    setup_s : float
        Mesh, fields and model initialization.
    mesh_s : float
        Mesh construction within setup time.
    linear_iterations : int
        Iterations summed across all scalar component solves.
    solve_s : float
        Fixed SIMPLE iterations.
    write_s : float
        Output writing; zero because the workload writes nothing.
    n_cells : int
        Cells of the computational grid.
    n_steps : int
        Completed steps.
    device : str
        ``"cpu"`` or ``"cuda"``.
    cpu_threads : int
        Torch intra-op threads.
    device_name : str
        CUDA device name or CPU description.
    torch_version : str
        Torch version string.
    """

    setup_s: float
    mesh_s: float
    linear_iterations: int
    solve_s: float
    write_s: float
    n_cells: int
    n_steps: int
    device: str
    cpu_threads: int
    device_name: str
    torch_version: str

    @property
    def elapsed_s(self) -> float:
        """Total measured time."""
        return self.setup_s + self.solve_s + self.write_s

    def to_dict(self) -> dict[str, str | int | float]:
        """JSON-ready fields including ``elapsed_s``.

        Returns
        -------
        dict
            Dataclass fields and the total elapsed time.
        """
        return {**asdict(self), "elapsed_s": self.elapsed_s}


def peak_memory(device: str) -> dict[str, int | None]:
    """Return lifetime process RSS and CUDA allocator peaks in bytes."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "process_peak_rss_bytes": peak
        if sys.platform == "darwin"
        else peak * 1024,
        "cuda_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated() if device == "cuda" else None
        ),
    }


def device_name(device: str) -> str:
    """Describe the device that runs the workload.

    Parameters
    ----------
    device : str
        ``"cpu"`` or ``"cuda"``.

    Returns
    -------
    str
        CUDA device name or CPU processor name.
    """
    if device == "cuda":
        return torch.cuda.get_device_name()
    return platform.processor() or platform.machine()


def run_case(config: GridfoamConfig) -> CaseResult:
    """Measure mesh, initialization and a fixed number of SIMPLE steps.

    The runner modules are imported inside the timed setup. CUDA is
    synchronized before and after each timed region. Convergence does
    not stop the loop and nothing is written.

    Parameters
    ----------
    config : GridfoamConfig
        Case from :func:`load_case`.

    Returns
    -------
    CaseResult
        Timings, grid size and environment.
    """
    device = config.simulator.device.value
    control = config.simulator.control
    delta_t = control.delta_t
    n_steps = int(control.end_time / delta_t)

    synchronize(device)
    start = time.perf_counter()
    from gridfoam.runner._initialize import start_models  # noqa: PLC0415
    from gridfoam.runner.fields import create_fields  # noqa: PLC0415
    from gridfoam.runner.mesh import CaseMesh  # noqa: PLC0415
    from gridfoam.runner.simulation import Simulation  # noqa: PLC0415

    mesh_start = time.perf_counter()
    mesh = CaseMesh.from_config(config)
    synchronize(device)
    mesh_s = time.perf_counter() - mesh_start
    fields = create_fields(mesh.grid, config.simulator.conditions)
    case = start_models(Simulation.create(config, mesh, fields))
    synchronize(device)
    setup_s = time.perf_counter() - start

    start = time.perf_counter()
    linear_iterations = 0
    for index in range(1, n_steps + 1):
        records = case.step(index, index * delta_t, delta_t, delta_t).records
        linear_iterations += sum(
            component.n_iterations
            for record in records
            for component in record.performance.components
        )
    synchronize(device)
    solve_s = time.perf_counter() - start

    return CaseResult(
        setup_s=setup_s,
        mesh_s=mesh_s,
        linear_iterations=linear_iterations,
        solve_s=solve_s,
        write_s=0.0,
        n_cells=mesh.grid.num_cells,
        n_steps=n_steps,
        device=device,
        cpu_threads=torch.get_num_threads(),
        device_name=device_name(device),
        torch_version=torch.__version__,
    )
