"""Select a turbulence transport implementation from case settings."""

from __future__ import annotations

from collections.abc import Mapping

from torch import Tensor

from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.config.property import TurbulenceConfig
from gridfoam.meta.enums import EquationName
from gridfoam.meta.term_names import TermName
from gridfoam.physics.turbulence.models import turbulence_enabled
from gridfoam.physics.turbulence.transport.algebraic import LaminarTransport
from gridfoam.physics.turbulence.transport.interfaces import ITurbulenceModel
from gridfoam.physics.turbulence.transport.registry import closure_class


def make_turbulence(
    model: TurbulenceConfig,
    scheme: IDiscretization,
    solution: ISolverProvider,
    *,
    operators: Mapping[tuple[EquationName, TermName], Tensor] | None = None,
    memories: Mapping[EquationName, CrankNicolsonMemory] | None = None,
) -> ITurbulenceModel:
    """Select an implementation once from case settings.

    Callers keep the returned model and call ``momentum_viscosity`` and
    ``correct`` on it. Each call reads the supplied state and returns a
    new one. A closure with ``turbulence off`` becomes
    :class:`LaminarTransport`.

    Parameters
    ----------
    model : TurbulenceConfig
        Incompressible turbulence model from the case.
    scheme : IDiscretization
        ``fvSchemes`` for the closure gradient and transport equations.
    solution : ISolverProvider
        Solvers and equation relaxation, looked up by field name.
    operators : mapping, optional
        Weights keyed by ``(equation name, term name)``. Unlisted terms
        keep weight one.
    memories : mapping, optional
        Persistent Crank-Nicolson histories keyed by equation name.
        Each transported equation needs its own history.

    Returns
    -------
    ITurbulenceModel
        The closure registered for ``model``.

    Raises
    ------
    ValueError
        ``model`` is not a registered closure.
    """
    closure = closure_class(model)
    if not turbulence_enabled(model):
        closure = LaminarTransport
    return closure(
        model, scheme, solution, operators=operators, memories=memories
    )
