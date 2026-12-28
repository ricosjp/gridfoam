"""Compare the 25-degree Ahmed body drag history with the Graz experiment.

The bundled history retains just the iteration and drag columns from the
500-step SST example. Pass --coefficients to analyze a new simulation.
The physical discrepancy is reported even when the drag has settled.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from verifications._common import save_figure
from verifications._report import write_table

_HERE = Path(__file__).resolve().parent
_FIGURE = _HERE / "plots" / "drag.png"
_REFERENCE = 0.299
_WINDOW = 50


def read_history(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Require one finite drag coefficient per consecutive SIMPLE iteration."""
    data = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
    steps, drag = data["time"], data["Cd"]
    if (
        len(steps) < _WINDOW
        or not np.all(np.diff(steps) == 1)
        or not np.isfinite(drag).all()
    ):
        raise ValueError("expected at least 50 consecutive finite drag samples")
    return steps, drag


def main() -> None:
    """Quantify the gap separately from the variation over the last 50 steps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--coefficients", type=Path, default=_HERE / "history.csv"
    )
    steps, drag = read_history(parser.parse_args().coefficients)
    tail = drag[-_WINDOW:]
    average = tail.mean()
    gap = average / _REFERENCE - 1
    print(f"Mean Cd {average:.5f}, gap {gap:+.1%} (diagnostic only)")
    figure, axis = plt.subplots(figsize=(7, 3.8))
    axis.plot(steps, drag, label="SST")
    axis.axhline(_REFERENCE, color="black", linestyle="--", label="Graz, 25°")
    axis.axvspan(steps[-_WINDOW], steps[-1], alpha=0.12, label="Mean window")
    axis.set(xlabel="SIMPLE iteration", ylabel="Drag coefficient")
    axis.legend()
    save_figure(figure, _FIGURE)
    write_table(
        _FIGURE,
        ["Iterations", "Mean Cd", "Experiment", "Gap", "Peak-to-peak Cd"],
        [
            [
                f"{steps[-_WINDOW]:g}–{steps[-1]:g}",
                f"{average:.5f}",
                _REFERENCE,
                f"{gap:+.1%}",
                f"{np.ptp(tail):.2g}",
            ]
        ],
    )


if __name__ == "__main__":
    main()
