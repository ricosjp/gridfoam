"""Physical models a case enables, and what each asks of the runner.

The runner validates fields, allocates time histories, initialises
fields, reports residuals and assembles coupled stages without knowing
any model. Each :class:`IPhysicsModule` declares its part, and
:func:`select_modules` is the one place that decides which modules a
case uses.

``interfaces``
    :class:`IPhysicsModule`, :class:`IModuleCase` and
    :class:`FieldRequirement`.
``flow``, ``equations``, ``turbulence``, ``heat``
    One module per physical domain.
``selection``
    :func:`select_modules`.

Adding a physical domain means a new file here and one line in
:func:`select_modules`.
"""

from gridfoam.runner.physics_modules.equations import EquationsModule
from gridfoam.runner.physics_modules.flow import FlowModule
from gridfoam.runner.physics_modules.heat import HeatModule
from gridfoam.runner.physics_modules.interfaces import (
    FieldRequirement,
    IModuleCase,
    IPhysicsModule,
)
from gridfoam.runner.physics_modules.selection import select_modules
from gridfoam.runner.physics_modules.turbulence import TurbulenceModule

__all__ = [
    "EquationsModule",
    "FieldRequirement",
    "IModuleCase",
    "FlowModule",
    "HeatModule",
    "IPhysicsModule",
    "TurbulenceModule",
    "select_modules",
]
