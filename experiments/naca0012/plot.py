"""Plot the NACA 0012 runs of run.py against experiment and CFL3D SST.

Writes, under ``outputs/plots/``:

``forces.png``
    ``Cl`` against alpha and ``Cd`` against ``Cl``: Ladson (1988, tripped,
    80 and 120 grit), CFL3D SST and gridfoam.
``surface_alpha_<a>.png``
    ``Cp``, ``Cf`` and the first-cell ``y+`` along the chord at one angle.

Run from the repository root after run.py::

    uv run python experiments/naca0012/plot.py
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("experiments/naca0012")
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
PLOTS = OUTPUTS / "plots"

Zones = dict[str, np.ndarray]


def read_zones(path: Path) -> Zones:
    """Tecplot-style ``zone, t="..."`` blocks of numeric rows."""
    zones: dict[str, list[list[float]]] = {}
    current: list[list[float]] | None = None
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.lower().startswith("zone"):
            match = re.search(r't="([^"]*)"', line)
            current = zones.setdefault(match.group(1) if match else "", [])
        elif line and not line.startswith(("#", "variables")):
            if current is None:
                current = zones.setdefault("", [])
            current.append([float(value) for value in line.split()])
    return {name: np.array(rows) for name, rows in zones.items()}


def _zone(zones: Zones, alpha: float, *, extra: str = "") -> np.ndarray | None:
    """The zone whose title names ``alpha`` (to the nearest degree)."""
    for name, rows in zones.items():
        match = re.search(r"alpha=\s*([-\d.]+)", name)
        if (
            match
            and round(float(match.group(1))) == round(alpha)
            and extra in name
        ):
            return rows
    return None


def _runs() -> list[dict[str, float]]:
    runs = [
        json.loads(path.read_text())
        for path in sorted(OUTPUTS.glob("alpha_*/summary.json"))
    ]
    return sorted(runs, key=lambda run: run["alpha"])


def plot_forces(runs: list[dict[str, float]]) -> Path:
    ladson = read_zones(DATA / "CLCD_Ladson_expdata.dat")
    cfl3d = read_zones(DATA / "n0012clcd_cfl3d_sst.dat")[""]
    fig, (ax_cl, ax_cd) = plt.subplots(
        1, 2, figsize=(11.0, 4.5), layout="constrained"
    )
    for (name, rows), marker in zip(
        ladson.items(), ("o", "s", "v"), strict=False
    ):
        label = f"Ladson (1988), {name}"
        ax_cl.plot(
            rows[:, 0],
            rows[:, 1],
            marker,
            mfc="none",
            color="0.45",
            label=label,
        )
        ax_cd.plot(
            rows[:, 1],
            rows[:, 2],
            marker,
            mfc="none",
            color="0.45",
            label=label,
        )
    ax_cl.plot(cfl3d[:, 0], cfl3d[:, 1], "k^-", label="CFL3D SST (TMR)")
    ax_cd.plot(cfl3d[:, 1], cfl3d[:, 2], "k^-", label="CFL3D SST (TMR)")
    if runs:
        alpha = [run["alpha"] for run in runs]
        cl = [run["cl"] for run in runs]
        cd = [run["cd"] for run in runs]
        ax_cl.plot(alpha, cl, "D", color="C0", ms=8, label="gridfoam SST")
        ax_cd.plot(cl, cd, "D", color="C0", ms=8, label="gridfoam SST")
    ax_cl.set(xlabel="alpha [deg]", ylabel="Cl", xlim=(-1, 20), title="Lift")
    ax_cd.set(xlabel="Cl", ylabel="Cd", ylim=(0.0, 0.03), title="Drag")
    for ax in (ax_cl, ax_cd):
        ax.grid(True, linestyle=":", linewidth=0.6)
        ax.legend(fontsize=8)
    fig.suptitle("NACA 0012, Re = 6e6")
    return _save(fig, "forces.png")


def plot_surface(alpha: float) -> Path | None:
    folder = OUTPUTS / f"alpha_{alpha:g}"
    if not (folder / "surface.csv").exists():
        return None
    surface = np.loadtxt(folder / "surface.csv", delimiter=",", skiprows=1)
    with (folder / "strips.csv").open() as f:
        strips = list(csv.DictReader(f))
    fig, (ax_cp, ax_cf, ax_yp) = plt.subplots(
        1, 3, figsize=(15.0, 4.5), layout="constrained"
    )

    upper = surface[:, 1] >= 0.0
    ax_cp.plot(
        surface[upper, 0],
        surface[upper, 2],
        ".",
        ms=2,
        color="C0",
        label="gridfoam, upper",
    )
    ax_cp.plot(
        surface[~upper, 0],
        surface[~upper, 2],
        ".",
        ms=2,
        color="C1",
        label="gridfoam, lower",
    )
    cfl3d = _zone(read_zones(DATA / "n0012cp_cfl3d_sst.dat"), alpha)
    if cfl3d is not None:
        ax_cp.plot(cfl3d[:, 0], cfl3d[:, 1], "k-", lw=1.0, label="CFL3D SST")
    gregory = _zone(read_zones(DATA / "CP_Gregory_expdata.dat"), alpha)
    if gregory is not None:
        ax_cp.plot(
            gregory[:, 0],
            gregory[:, 1],
            "o",
            mfc="none",
            color="0.4",
            label="Gregory & O'Reilly, upper",
        )
    ladson = _zone(
        read_zones(DATA / "CP_Ladson.dat"), alpha, extra="Re=6 million"
    )
    if ladson is not None:
        ax_cp.plot(
            ladson[:, 0],
            ladson[:, 1],
            "s",
            mfc="none",
            color="0.6",
            label="Ladson et al., Re 6e6",
        )
    ax_cp.invert_yaxis()
    ax_cp.set(xlabel="x/c", ylabel="Cp", title="Surface pressure")

    cf_ref = read_zones(DATA / "n0012cf_cfl3d_sst.dat")
    for side, color in (("upper", "C0"), ("lower", "C1")):
        rows = [row for row in strips if row["surface"] == side]
        x = [float(row["x"]) for row in rows]
        ax_cf.plot(
            x,
            [float(row["cf"]) for row in rows],
            "o-",
            ms=3,
            color=color,
            label=f"gridfoam, {side}",
        )
        ax_yp.plot(
            x,
            [float(row["y_plus"]) for row in rows],
            "o-",
            ms=3,
            color=color,
            label=side,
        )
        reference = _zone(cf_ref, alpha, extra=side)
        if reference is not None:
            ax_cf.plot(
                reference[:, 0],
                reference[:, 1],
                "--",
                lw=1.0,
                color=color,
                label=f"CFL3D SST, {side}",
            )
    ax_cf.axhline(0.0, color="k", lw=0.6)
    ax_cf.set(
        xlabel="x/c",
        ylabel="Cf",
        ylim=(-0.002, 0.01),
        title="Skin friction (strip mean)",
    )
    ax_yp.axhspan(30.0, 300.0, color="0.9", label="log-law range")
    ax_yp.set(
        xlabel="x/c",
        ylabel="y+",
        yscale="log",
        title="First-cell y+ (strip mean)",
    )
    for ax in (ax_cp, ax_cf, ax_yp):
        ax.grid(True, linestyle=":", linewidth=0.6)
        ax.legend(fontsize=7)
    fig.suptitle(f"NACA 0012, Re = 6e6, alpha = {alpha:g} deg")
    return _save(fig, f"surface_alpha_{alpha:g}.png")


def _save(fig: plt.Figure, name: str) -> Path:
    PLOTS.mkdir(parents=True, exist_ok=True)
    path = PLOTS / name
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    runs = _runs()
    cfl3d = read_zones(DATA / "n0012clcd_cfl3d_sst.dat")[""]
    for run in runs:
        reference = cfl3d[np.isclose(cfl3d[:, 0], run["alpha"])]
        line = (
            f"alpha {run['alpha']:5.1f}  Cl {run['cl']:.4f}  Cd {run['cd']:.5f}"
        )
        if len(reference):
            cl_ref, cd_ref = reference[0, 1], reference[0, 2]
            line += f"  (CFL3D SST Cl {cl_ref:.4f}  Cd {cd_ref:.5f})"
        line += f"  steps {run['steps']}  converged {run['converged']}"
        print(line)
    print(plot_forces(runs))
    for run in runs:
        print(plot_surface(run["alpha"]))


if __name__ == "__main__":
    main()
