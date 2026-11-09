"""Shared ``oldTime`` archive for cell and face fields.

Fields chain ``old_time`` and set ``delta_t0`` to the step that produced
the archive. The depth follows what the ``ddt`` scheme reads.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gridfoam.core.fields.cell import CellField
    from gridfoam.core.fields.face import FaceField


def retained_old_time[F: CellField | FaceField](
    field: F | None, levels: int
) -> F | None:
    """Trim an ``old_time`` chain to ``levels`` archived steps.

    Parameters
    ----------
    field : CellField or FaceField or None
        Head of an ``old_time`` chain, or ``None``.
    levels : int
        Number of archived steps to keep.

    Returns
    -------
    CellField or FaceField or None
        Chain trimmed to ``levels`` steps, or ``None`` when none remain.
    """
    if field is None or levels <= 0:
        return None
    trimmed = retained_old_time(field.old_time, levels - 1)
    return replace(field, old_time=trimmed)


def store_old_time[F: CellField | FaceField](
    field: F, dt: float, levels: int, **snapshot_overrides: object
) -> F:
    """Archive ``field`` as its own ``old_time``, OpenFOAM ``storeOldTime``.

    ``dt`` becomes ``delta_t0``. ``levels``: ``1`` Euler, ``2`` backward /
    Crank-Nicolson; ``0`` clears history. ``snapshot_overrides`` reset
    attributes on the archived copy (e.g. ``prev_iter=None``).

    Parameters
    ----------
    field : CellField or FaceField
        Field whose current values are archived.
    dt : float
        Positive finite step that produced the values being archived.
    levels : int
        Number of archived steps the chain should keep.
    **snapshot_overrides : object
        Attributes reset on the archived copy.

    Returns
    -------
    CellField or FaceField
        Field with the requested ``old_time`` archive.

    Raises
    ------
    ValueError
        ``levels`` is nonzero and ``dt`` is not a finite positive step.
    """
    if levels == 0:
        if field.old_time is None:
            return field
        return replace(field, old_time=None)
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("store_old_time requires a finite positive step")
    history = retained_old_time(field.old_time, levels - 1)
    snapshot = replace(field, old_time=history, **snapshot_overrides)
    return replace(field, old_time=snapshot, delta_t0=dt)
