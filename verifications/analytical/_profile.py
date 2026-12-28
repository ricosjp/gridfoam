"""Compare a computed profile and a reference at the same sampling points."""

from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
from torch import Tensor
from verifications._common import profile, save_figure
from verifications._report import write_table

from gridfoam.meta.field_names import TEMPERATURE
from gridfoam.runner import Runner


def show_profile(
    path: Path,
    coordinate: Tensor,
    computed: Tensor,
    reference: Tensor,
    *,
    quantity: str,
    limit: float,
    horizontal: bool = False,
) -> None:
    """Plot a profile and signed error and record the maximum gap."""
    delta = computed - reference
    maximum = float(delta.abs().max())
    print(f"max |{quantity} - reference| = {maximum:.4g}")
    if not maximum <= limit:
        raise SystemExit(f"{quantity} profile exceeds {limit:g}")
    fig, (profile, error) = plt.subplots(
        1, 2, figsize=(8, 3.8), layout="constrained"
    )
    for field, style, name in [
        (reference, "k-", "Reference"),
        (computed, "o", "gridfoam"),
    ]:
        x, y = (coordinate, field) if horizontal else (field, coordinate)
        profile.plot(x, y, style, label=name, markersize=4, fillstyle="none")
    profile.legend()
    if horizontal:
        profile.set(xlabel="x", ylabel=quantity)
        error.plot(coordinate, delta, ".-")
        error.axhline(0, color="0.4", linestyle=":")
        error.set(xlabel="x", ylabel="gridfoam − reference")
    else:
        profile.set(xlabel=quantity, ylabel="y")
        error.plot(delta, coordinate, ".-")
        error.axvline(0, color="0.4", linestyle=":")
        error.set(xlabel="gridfoam − reference", ylabel="y")
    save_figure(fig, path)
    write_table(
        path,
        ["Samples", "Maximum absolute error", "Limit"],
        [(coordinate.numel(), f"{maximum:.3g}", f"{limit:g}")],
    )


def conduction_profile(case: Path) -> tuple[Tensor, Tensor]:
    """Require a converged, motionless slab before comparing temperatures."""
    state = Runner.from_config(case).run()
    if not state.converged:
        raise SystemExit("conduction did not reach residual control")
    if not float(state.velocity.data.norm(dim=1).max()) <= 1e-8:
        raise SystemExit("nonzero velocity in a conduction problem")
    print("Steps", state.index)
    return profile(state.fields[TEMPERATURE])


def check_channel(
    path: Path,
    solution: tuple[Tensor, Tensor, int],
    exact: Callable[[Tensor], Tensor],
    *,
    limit: float,
) -> None:
    """Compare the converged non-Newtonian velocity with its reference."""
    y, velocity, steps = solution
    print("Steps", steps)
    show_profile(path, y, velocity, exact(y), quantity="u", limit=limit)
    print(path)
