"""Select a turbulence model from case settings."""

from __future__ import annotations

from gridfoam.equation.context import SolverContext
from gridfoam.meta.config.property import TurbulenceConfig
from gridfoam.physics.turbulence.models import turbulence_enabled
from gridfoam.physics.turbulence.transport.algebraic import laminar_model
from gridfoam.physics.turbulence.transport.interfaces import ITurbulenceModel
from gridfoam.physics.turbulence.transport.registry import closure_of


def make_turbulence(
    model: TurbulenceConfig, context: SolverContext
) -> ITurbulenceModel:
    """Assemble the model of a closure once from case settings.

    Callers keep the returned model and call ``momentum_viscosity`` and
    ``correct`` on it. Each call reads the supplied state and returns a
    new one. A closure with ``turbulence off`` keeps ``nut = 0``.

    Parameters
    ----------
    model : TurbulenceConfig
        Incompressible turbulence model from the case.
    context : SolverContext
        Discretisation, solvers, term weights and time histories.

    Returns
    -------
    ITurbulenceModel
        The model registered for ``model``.

    Raises
    ------
    ValueError
        ``model`` is not a registered closure.
    """
    closure = closure_of(model)
    if not turbulence_enabled(model):
        return laminar_model(model, context)
    return closure.build(model, context)
