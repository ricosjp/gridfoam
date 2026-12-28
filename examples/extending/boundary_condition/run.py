"""Add a boundary condition: a parabolic inlet profile.

Interface
    :class:`~gridfoam.boundary.conditions.interfaces.LocalBoundaryCondition`
    (boundary layer). ``evaluate`` returns, per face of one patch side,
    the mixed coefficients ``(fraction, value, gradient)`` of
    ``psi_b = fraction value + (1 - fraction)(psi_P + d gradient)``; a
    fixed value has ``fraction = 1``. A condition that reads other fields
    or fluxes subclasses
    :class:`~gridfoam.boundary.conditions.interfaces.CoupledBoundaryCondition`
    instead and takes them from ``BoundaryInputs`` in ``evaluate_with``.

Plug-in point
    A condition belongs to a ``CellField``.
    ``Runner.prepare(boundary_conditions={U: {xMinus: inlet}})`` replaces
    the configured inlet of ``U`` before ``phi`` is formed, and again on
    the new grid after every remesh. The case's YAML condition only
    reserves the patch. ``type`` may be any name; the class flags tell
    gridfoam how to treat the patch. A condition that changes in time is
    installed for each step by a ``before_step`` hook with
    ``case.state.with_fields({U: u.with_boundary_conditions(...)})``.

What it computes
    Laminar flow in a plane channel fed with
    ``u = u_max 4 eta (1 - eta)``, ``eta = (y - y_0) / H``, the developed
    Poiseuille profile, which the channel then keeps down to the outlet.

Run from the repository root:

    uv run python -m examples.extending.boundary_condition.run
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, final, override

import yaml
from jaxtyping import Float
from torch import Tensor

from gridfoam.boundary.conditions.helpers import patch_fraction, patch_zero
from gridfoam.boundary.conditions.interfaces import (
    Evaluation,
    LocalBoundaryCondition,
)
from gridfoam.core.fields import CellField
from gridfoam.core.fields.boundary import require_boundary
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.meta.field_names import VELOCITY
from gridfoam.runner import Runner, StepResult

_CASE = Path(__file__).resolve().parent / "case.yaml"
_INLET = DomainBoundaryPatch.X_MINUS
_OUTLET = DomainBoundaryPatch.X_PLUS


@final
class ParabolicInlet(LocalBoundaryCondition):
    """Fixed ``x`` velocity ``u_max 4 eta (1 - eta)`` across ``y``.

    The class flags say what the rest of gridfoam may assume: the face
    value does not depend on the cell (``fixes_value``), and the pressure
    correction must not overwrite it (``assignable = False``).

    Parameters
    ----------
    u_max : float
        Centerline speed.
    lower, upper : float
        ``y`` of the two walls.
    """

    type: ClassVar[str] = "parabolicInlet"
    fixes_value: ClassVar[bool] = True
    assignable: ClassVar[bool] = False

    def __init__(self, u_max: float, lower: float, upper: float) -> None:
        self.u_max = u_max
        self.lower = lower
        self.upper = upper

    def profile(self, y: Float[Tensor, " F"]) -> Float[Tensor, " F"]:
        """Return the prescribed ``x`` velocity at heights ``y``.

        Parameters
        ----------
        y : Tensor
            Heights of the faces.

        Returns
        -------
        Tensor
            ``u_max 4 eta (1 - eta)``.
        """
        eta = (y - self.lower) / (self.upper - self.lower)
        return self.u_max * 4.0 * eta * (1.0 - eta)

    @override
    def evaluate(self, field: CellField, patch: PatchFaces) -> Evaluation:
        faces = patch.face_centers(field.grid.cell_centers)
        value = patch_zero(field, patch)
        value[:, 0] = self.profile(faces[:, 1])
        return (
            patch_fraction(field, patch, 1.0),
            value,
            patch_zero(field, patch),
        )


@dataclass(frozen=True)
class InletSummary:
    """Inlet values and fluxes of the converged channel.

    Attributes
    ----------
    steps : int
        SIMPLE iterations run.
    face_error : float
        Largest gap between an inlet face velocity and the profile.
    inlet_flux : float
        Volume flow in through the inlet, ``-sum(phi)``.
    face_flux : float
        ``sum(profile(y_f) |S_f|)`` over the inlet faces.
    exact_flux : float
        ``(2/3) u_max H D``, the integral of the profile.
    outlet_flux : float
        Volume flow out through the outlet.
    peak_to_bulk : float
        Outlet ``max(u) / mean(u)``; 1.5 for the parabola.
    """

    steps: int
    face_error: float
    inlet_flux: float
    face_flux: float
    exact_flux: float
    outlet_flux: float
    peak_to_bulk: float


def run(
    output_dir: Path,
    *,
    resolution: int = 8,
    steps: int = 200,
    u_max: float = 1.5,
) -> InletSummary:
    """Run the channel with a parabolic inlet.

    Parameters
    ----------
    output_dir : Path
        Directory of the snapshot files.
    resolution : int, optional
        Cells across the channel; the length gets twice as many.
    steps : int, optional
        Largest number of SIMPLE iterations.
    u_max : float, optional
        Centerline speed of the inlet profile.

    Returns
    -------
    InletSummary
        Inlet values, fluxes and the outlet profile.
    """
    data: dict[str, Any] = yaml.safe_load(_CASE.read_text())
    data["fluxel"]["root_resolution"] = [2 * resolution, resolution, 1]
    control = data["simulator"]["control"]
    control["endTime"] = steps
    control["writeInterval"] = steps
    control["output"]["output_dir"] = str(output_dir)
    config = GridfoamConfig.model_validate(data)
    domain = data["fluxel"]["domain"]
    inlet = ParabolicInlet(u_max, domain["lower"][1], domain["upper"][1])
    runner = Runner.from_config(config)
    case = runner.prepare(boundary_conditions={VELOCITY: {_INLET: inlet}})
    state = runner.run(case)
    return _summary(state, inlet)


def _summary(state: StepResult, inlet: ParabolicInlet) -> InletSummary:
    """Compare the inlet faces with the profile and its integral."""
    grid = state.velocity.grid
    (patch,) = grid.patches[_INLET]
    (outlet,) = grid.patches[_OUTLET]
    expected = inlet.profile(patch.face_centers(grid.cell_centers)[:, 1])
    values = require_boundary(state.velocity).psi.on_patch(patch)
    area = patch.Sf.norm(dim=-1)
    height = inlet.upper - inlet.lower
    depth = float(area.sum()) / height
    speed = state.velocity.data[outlet.adj_cells, 0]
    return InletSummary(
        steps=state.index,
        face_error=float((values[:, 0] - expected).abs().max()),
        inlet_flux=-float(state.phi.on_patch(patch).sum()),
        face_flux=float((expected * area).sum()),
        exact_flux=2.0 / 3.0 * inlet.u_max * height * depth,
        outlet_flux=float(state.phi.on_patch(outlet).sum()),
        peak_to_bulk=float(speed.max() / speed.mean()),
    )


def main() -> None:
    """Run a finer channel and print the inlet check."""
    summary = run(Path(__file__).parent / "outputs", resolution=16, steps=500)
    print(
        f"steps {summary.steps}: inlet face error {summary.face_error:.2e}, "
        f"flux {summary.inlet_flux:.5f} (faces {summary.face_flux:.5f}, "
        f"exact {summary.exact_flux:.5f}), outlet {summary.outlet_flux:.5f}, "
        f"outlet max(u)/mean(u) {summary.peak_to_bulk:.3f}"
    )


if __name__ == "__main__":
    main()
