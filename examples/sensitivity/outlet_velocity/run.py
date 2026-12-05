"""Outlet-velocity sensitivity to momentum diffusion / convection weights.

QoI ``J`` is the mean streamwise speed in a near-outlet box of a
pressure-driven Poiseuille channel. Operator bindings scale the
assembled ``U`` terms

* ``laplacian(nuEff,U)`` — viscous diffusion (dominant for Stokes)
* ``div(phi,U)`` — convection
* ``div((nuEff*dev2(T(grad(U)))))`` — explicit stress divergence

One autograd pass gives ``dJ/dw`` at unit weights; central finite
differences check the gradients.

Run from the repository root:

    uv run python examples/sensitivity/outlet_velocity/run.py
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor

from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import NU_EFF, VELOCITY
from gridfoam.meta.term_names import (
    TermName,
    div_name,
    laplacian_name,
    stress_divergence_name,
)

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from examples.sensitivity._common import (  # noqa: E402
    autograd_grads,
    central_fd,
    plot_comparison,
    probe,
    report,
    scalar,
    solve,
)

_HERE = Path(__file__).resolve().parent
_CASE = _HERE / "case.yaml"
_PLOT = _HERE / "plots" / "sensitivity.png"
_ITERS = 40
_MAX_REL_ERR = 1.0e-5  # FD truncation is about 1e-6
_DIFFUSION = laplacian_name(VELOCITY, NU_EFF)
_CONVECTION = div_name(VELOCITY)
_STRESS = stress_divergence_name(VELOCITY)
_TERMS = (_DIFFUSION, _CONVECTION, _STRESS)
_LABELS = (
    "laplacian(nuEff,U)",
    "div(phi,U)",
    "div(dev2)",
)
_PROBE = probe("U", (0.8, 0.05, 0.0), (1.0, 0.15, 0.1))


def main() -> None:
    """Compare autograd and FD sensitivities of outlet ``U_x``."""
    if not _CASE.is_file():
        raise SystemExit("run from the repository root")
    weights = [scalar(1.0, requires_grad=True) for _ in _TERMS]
    objective = _forward(dict(zip(_TERMS, weights, strict=True)))
    # Outlet probe returns a vector; streamwise component is the QoI.
    qoi = objective[0]
    autograd = autograd_grads(weights, qoi)
    base = dict.fromkeys(_TERMS, 1.0)
    finite = central_fd(_TERMS, base, _eval_detached)
    rows = report(
        _LABELS,
        autograd,
        finite,
        objective=float(qoi.detach()),
        max_rel_err=_MAX_REL_ERR,
    )
    plot_comparison(rows, _PLOT, ylabel=r"$dU_{x,\mathrm{out}}/dw$")


def _eval_detached(params: Mapping[TermName, float]) -> float:
    """Outlet ``U_x`` with no gradient tape."""
    with torch.no_grad():
        value = _forward({name: scalar(params[name]) for name in _TERMS})
    return float(value[0])


def _forward(weights: Mapping[str, Tensor]) -> Tensor:
    """Outlet mean velocity for the given ``U`` operator weights."""
    return solve(
        _CASE,
        _PROBE,
        iterations=_ITERS,
        operators={
            (EquationName.MOMENTUM, name): weights[name] for name in _TERMS
        },
    )


if __name__ == "__main__":
    main()
