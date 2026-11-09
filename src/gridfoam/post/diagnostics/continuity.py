"""Volume-weighted continuity errors of the corrected volumetric flux."""

import math

from gridfoam.core.fields import FaceField
from gridfoam.fv.operators.div import gauss_div


def compute_continuity_error(
    phi: FaceField, delta_t: float
) -> tuple[float, float]:
    """Return ``dt*mean_V(abs(div(phi)))`` and ``dt*mean_V(div(phi))``.

    Uses every cell and all domain/immersed face blocks of the grid, matching
    the finite-volume divergence operator. The caller accumulates the signed
    global value on every completed step, including steps not written to CSV.

    Parameters
    ----------
    phi : FaceField
        Scalar volumetric flux.
    delta_t : float
        Finite positive time step.

    Returns
    -------
    local : float
        ``dt*mean_V(abs(div(phi)))``.
    global_error : float
        ``dt*mean_V(div(phi))``.

    Raises
    ------
    ValueError
        ``phi`` is not a scalar flux, or ``delta_t`` is not finite and
        positive.
    """
    if phi.component_shape != ():
        raise ValueError("continuity requires a scalar volumetric flux")
    if not math.isfinite(delta_t) or delta_t <= 0:
        raise ValueError("continuity requires finite positive deltaT")
    volumes = phi.grid.cell_volumes
    divergence = gauss_div(phi.grid, phi)
    total = volumes.sum()
    local = delta_t * (divergence.abs() * volumes).sum() / total
    global_error = delta_t * (divergence * volumes).sum() / total
    return float(local.item()), float(global_error.item())
