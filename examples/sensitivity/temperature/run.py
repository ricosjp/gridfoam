"""Temperature-probe sensitivity to energy diffusion / convection weights.

QoI ``J`` is the mid-channel mean temperature. Operator bindings scale

* ``laplacian(alphaEff,T)`` — thermal diffusion
* ``div(phi,T)`` — enthalpy convection

One autograd pass gives ``dJ/dw`` at unit weights; central finite
differences check the gradients.

Run from the repository root:

    uv run python examples/sensitivity/temperature/run.py
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor

from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import ALPHA_EFF, TEMPERATURE
from gridfoam.meta.term_names import TermName, div_name, laplacian_name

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
_ITERS = 10
_MAX_REL_ERR = 1.0e-5  # FD truncation is about 1e-6
_DIFFUSION = laplacian_name(TEMPERATURE, ALPHA_EFF)
_CONVECTION = div_name(TEMPERATURE)
_TERMS = (_DIFFUSION, _CONVECTION)
_LABELS = ("laplacian(alphaEff,T)", "div(phi,T)")
_PROBE = probe("T", (0.55, 0.08, 0.0), (0.9, 0.12, 0.1))


def main() -> None:
    """Compare autograd and FD sensitivities of mid-channel ``T``."""
    if not _CASE.is_file():
        raise SystemExit("run from the repository root")
    weights = [scalar(1.0, requires_grad=True) for _ in _TERMS]
    qoi = _forward(dict(zip(_TERMS, weights, strict=True)))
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
    plot_comparison(rows, _PLOT, ylabel=r"$dT_{\mathrm{mid}}/dw$")


def _eval_detached(params: Mapping[TermName, float]) -> float:
    """Mid-channel ``T`` with no gradient tape."""
    with torch.no_grad():
        value = _forward({name: scalar(params[name]) for name in _TERMS})
    return float(value)


def _forward(weights: Mapping[str, Tensor]) -> Tensor:
    """Mid-channel mean ``T`` for the given ``T`` operator weights."""
    return solve(
        _CASE,
        _PROBE,
        iterations=_ITERS,
        operators={
            (EquationName.TEMPERATURE, name): weights[name] for name in _TERMS
        },
    )


if __name__ == "__main__":
    main()
