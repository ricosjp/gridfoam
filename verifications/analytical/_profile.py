"""Compare a computed profile and a reference at the same sampling points."""

from pathlib import Path

import matplotlib.pyplot as plt
from torch import Tensor
from verifications._common import save_figure
from verifications._report import write_table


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
