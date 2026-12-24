"""Record warm motorBike timings in a fresh process per device."""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
from pathlib import Path

import torch

from tests.profile.case import (
    add_case_arguments,
    config_id,
    configure_device,
    load_case,
    positive_int,
    run_case,
)


def measure(args: argparse.Namespace) -> dict[str, object]:
    """Collect warm samples and peak memory for one device.

    Parameters
    ----------
    args : argparse.Namespace
        Device, shared case options and number of measured runs.

    Returns
    -------
    dict
        JSON-ready measurements, or an explicit unavailable-device result.
    """
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        return {"device": device, "status": "unavailable", "samples": 0}

    configure_device(device, args.cpu_threads)
    config = load_case(
        args.case_config, device, args.resolution, args.steps, args.end_time
    )
    # Keep imports, allocation pools and first-use kernels out of the samples.
    run_case(config)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    results = [run_case(config) for _ in range(args.rounds)]
    first = results[0]
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "status": "measured",
        "device": device,
        "device_name": first.device_name,
        "torch_version": first.torch_version,
        "cpu_threads": first.cpu_threads,
        "config_id": config_id(config),
        "n_cells": first.n_cells,
        "n_steps": first.n_steps,
        "samples": len(results),
        "mesh_median_s": statistics.median(r.mesh_s for r in results),
        "setup_median_s": statistics.median(r.setup_s for r in results),
        "solve_median_s": statistics.median(r.solve_s for r in results),
        "linear_iterations": [r.linear_iterations for r in results],
        "process_peak_rss_bytes": peak
        if sys.platform == "darwin"
        else peak * 1024,
        "cuda_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated() if device == "cuda" else None
        ),
    }


def main() -> None:
    """Print JSON or write it to the requested path."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_case_arguments(parser)
    parser.set_defaults(cpu_threads=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rounds", type=positive_int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(measure(args), indent=2)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
