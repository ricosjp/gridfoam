"""Blasius flat-plate profile against Howarth's table.

``Re_L = 10^4``. The plate starts at ``x = 0``, downstream of the
uniform inlet at ``x = -0.25``. The upper boundary allows displacement
flow to leave the domain. The sample is the cell column nearest
``x = 0.6``; ``eta = y sqrt(U / (nu x))`` and the curve is ``u/U``.

Run from the repository root:

    uv run python validations/flow/blasius/run.py
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import ClassVar, final, override

import matplotlib.pyplot as plt
import torch
from torch import Tensor

from gridfoam.boundary.conditions.basic import SlipBC
from gridfoam.boundary.conditions.interfaces import (
    Evaluation,
    LocalBoundaryCondition,
)
from gridfoam.core.fields import CellField
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.config import GridfoamConfig, load_config
from gridfoam.meta.config.condition import ValueBoundaryConfig
from gridfoam.meta.config.mesh import CartesianDomainConfig
from gridfoam.meta.config.property import NewtonianTransportConfig
from gridfoam.meta.enums import BoundaryConditionType, DomainBoundaryPatch
from gridfoam.meta.field_names import PHI, VELOCITY
from gridfoam.runner import Runner, RunState, Simulation
from gridfoam.runner.fields import initialise_flow

_LEADING_EDGE = 0.0
_STATION = 0.6
_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "profile.png"
# Howarth (1938), eta and f'.
_HOWARTH = (
    (0.0, 0.0),
    (0.4, 0.13277),
    (0.8, 0.26471),
    (1.2, 0.39378),
    (1.6, 0.51676),
    (2.0, 0.62977),
    (2.4, 0.72899),
    (2.8, 0.81152),
    (3.2, 0.87609),
    (3.6, 0.92333),
    (4.0, 0.95552),
    (4.4, 0.97587),
    (4.8, 0.98779),
    (5.2, 0.99425),
    (6.0, 0.99898),
    (8.0, 1.0),
)


def main() -> None:
    """Run the plate and write ``u/U`` against ``eta``."""
    config = load_config(_CASE)
    state = _run(config)
    x_coord, eta, speed = _profile(state, config)
    error = _mean_gap(eta, speed)
    outer = speed[(eta >= 6.0) & (eta <= 8.0)]
    if outer.numel() == 0:
        raise RuntimeError("Blasius profile does not sample the outer flow")
    outer_error = float((outer - 1.0).abs().max())
    print(
        f"steps {state.index}, x = {x_coord:.6f}, "
        f"mean |u/U - f'| {error:.4f}, outer |u/U - 1| {outer_error:.4f}"
    )
    _plot(x_coord, eta, speed)
    print(_PLOT)
    if not math.isfinite(error) or error > 0.03:
        raise SystemExit("Blasius profile left Howarth's table")
    if not math.isfinite(outer_error) or outer_error > 0.025:
        raise SystemExit("Blasius outer flow is not close to the free stream")


def _run(config: GridfoamConfig) -> RunState:
    """Steady plate. Stop early when the residual control is met."""
    state = Runner.from_config(config).run(before_step=_set_plate)
    if not state.converged:
        raise RuntimeError(f"Blasius did not converge in {state.index} steps")
    return state


@final
class _PlateBoundary(LocalBoundaryCondition):
    """Symmetry ahead of x = 0, no-slip on the plate downstream.

    Both parts are impermeable. ``SlipBC`` is final, so this wraps one for
    the symmetry part and copies its class flags: not assignable, so
    pressure correction cannot replace the prescribed normal velocity.
    """

    type: ClassVar[BoundaryConditionType] = SlipBC.type
    assignable: ClassVar[bool] = SlipBC.assignable

    def __init__(self) -> None:
        self._slip = SlipBC()

    @override
    def evaluate(self, field: CellField, patch: PatchFaces) -> Evaluation:
        center = field.grid.cell_centers[patch.adj_cells] + patch.d_vec
        on_plate = center[:, 0, None] >= _LEADING_EDGE
        fraction, value, gradient = self._slip.evaluate(field, patch)
        return (
            torch.where(on_plate, torch.ones_like(fraction), fraction),
            torch.where(on_plate, torch.zeros_like(value), value),
            torch.where(on_plate, torch.zeros_like(gradient), gradient),
        )


def _set_plate(case: Simulation, index: int, time: float) -> None:
    """Install the leading edge before the first momentum/pressure solve."""
    if index != 1:
        return
    velocity = case.fields[VELOCITY]
    assert velocity.boundary is not None
    patches = dict(velocity.boundary.patches)
    patches[DomainBoundaryPatch.Y_MINUS] = _PlateBoundary()
    case.fields[VELOCITY] = velocity.with_boundary_conditions(patches)
    case.fluxes[PHI] = initialise_flow(case.fields, case.pressure_name)


def _profile(
    state: RunState, config: GridfoamConfig
) -> tuple[float, Tensor, Tensor]:
    """``eta`` and ``u/U`` on the sample station, ordered by ``y``."""
    domain = config.fluxel.domain
    transport = config.simulator.flow_properties.transport
    inlet = config.simulator.conditions["U"].boundary["inlet"]
    assert isinstance(domain, CartesianDomainConfig)
    assert isinstance(transport, NewtonianTransportConfig)
    assert isinstance(inlet, ValueBoundaryConfig)
    freestream = float(
        torch.as_tensor(inlet.value, dtype=config.simulator.dtype)[0]
    )
    velocity = state.velocity
    centers = velocity.grid.cell_centers
    nearest = torch.argmin((centers[:, 0] - _STATION).abs())
    x_coord = float(centers[nearest, 0])
    mask = centers[:, 0] == x_coord
    order = torch.argsort(centers[mask, 1])
    y_coord = centers[mask, 1][order] - domain.lower[1]
    eta = y_coord * math.sqrt(
        freestream / (transport.nu * (x_coord - _LEADING_EDGE))
    )
    speed = velocity.data[mask, 0][order] / freestream
    return x_coord, eta, speed


def _mean_gap(eta: Tensor, speed: Tensor) -> float:
    """Mean gap at the same Howarth points on every mesh, 0 < eta <= 5."""
    if float(eta[-1]) < 5.0:
        raise ValueError("Blasius profile must cover eta <= 5")
    # Include the no-slip wall so coarse grids do not silently drop the
    # reference points below the first cell centre from the error metric.
    eta = torch.cat((eta.new_zeros(1), eta))
    speed = torch.cat((speed.new_zeros(1), speed))
    place = eta.new_tensor([item[0] for item in _HOWARTH])
    sample = speed.new_tensor([item[1] for item in _HOWARTH])
    span = (place > 0.0) & (place <= 5.0)
    upper = torch.searchsorted(eta, place[span])
    upper = torch.clamp(upper, min=1, max=eta.shape[0] - 1)
    lower = upper - 1
    weight = (place[span] - eta[lower]) / (eta[upper] - eta[lower])
    guessed = speed[lower] * (1.0 - weight) + speed[upper] * weight
    return float((guessed - sample[span]).abs().mean())


def _plot(x_coord: float, eta: Tensor, speed: Tensor) -> None:
    """Boundary-layer profile, ``eta`` upward."""
    eta_ref = [item[0] for item in _HOWARTH]
    speed_ref = [item[1] for item in _HOWARTH]
    figure, axis = plt.subplots(figsize=(6.0, 5.0))
    axis.plot(speed_ref, eta_ref, color="black", linewidth=1.5, label="Howarth")
    axis.plot(
        speed.numpy(),
        eta.numpy(),
        marker="o",
        linestyle="none",
        label="numerical",
    )
    axis.set_xlim(-0.05, 1.15)
    axis.set_ylim(0.0, 8.0)
    axis.set_xlabel("u / U")
    axis.set_ylabel("eta")
    axis.set_title(f"Blasius profile at x = {x_coord:.4f}")
    axis.legend(loc="best")
    figure.tight_layout()
    _PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
