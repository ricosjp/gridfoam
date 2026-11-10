"""Estimate viscosity through a YAML-prepared SIMPLE problem.

Run from the repository root with ``OMP_NUM_THREADS=1 uv run python
examples/optimize/simple_from_yaml.py``. Each evaluation unrolls a fixed
number of laminar SIMPLE iterations. No field snapshots are written.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from examples._differentiable import probe, solve  # noqa: E402

_CASE = Path(__file__).with_suffix(".yaml")
_ITERS = 40
_PROBE = probe("p", (0.0, 0.0, 0.0), (0.5, 1.0, 1.0))


def main() -> None:
    """Match a reference mid-channel pressure by moving ``nu``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if not _CASE.is_file():
        raise SystemExit("run from the repository root")
    reference_nu = torch.tensor(0.113, dtype=torch.float64)
    with torch.no_grad():
        target = solve(_CASE, _PROBE, iterations=_ITERS, nu=reference_nu)
    log_nu = torch.nn.Parameter(torch.tensor(0.2, dtype=torch.float64).log())
    optimizer = torch.optim.Adam([log_nu], lr=0.08)
    for step in range(args.steps):
        optimizer.zero_grad()
        nu = log_nu.exp()
        pressure = solve(_CASE, _PROBE, iterations=_ITERS, nu=nu)
        loss = ((pressure - target) / target).square()
        loss.backward()
        optimizer.step()
        print(f"step={step} nu={nu.item():.6f} loss={loss.item():.6g}")


if __name__ == "__main__":
    main()
