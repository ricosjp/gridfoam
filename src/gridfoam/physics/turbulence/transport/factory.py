"""Select a turbulence transport implementation from case settings."""

from __future__ import annotations

from collections.abc import Mapping

from torch import Tensor

from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.config.property import (
    KEpsilonTurbulence,
    RealizableKETurbulence,
    SpalartAllmarasTurbulence,
    TurbulenceConfig,
)
from gridfoam.meta.enums import EquationName
from gridfoam.meta.term_names import TermName
from gridfoam.physics.turbulence.models import solves_transport
from gridfoam.physics.turbulence.transport.algebraic import (
    AlgebraicTransport,
)
from gridfoam.physics.turbulence.transport.interfaces import ITurbulenceModel
from gridfoam.physics.turbulence.transport.ras.k_epsilon import (
    KEpsilonTransport,
    RealizableTransport,
)
from gridfoam.physics.turbulence.transport.ras.spalart_allmaras import (
    SpalartAllmarasTransport,
)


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
    new one.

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
        Algebraic closure, or the transported model named by ``model``.
    """
    if not solves_transport(model):
        return AlgebraicTransport(
            model, scheme, solution, operators=operators, memories=memories
        )
    match model:
        case KEpsilonTurbulence():
            return KEpsilonTransport(
                model, scheme, solution, operators=operators, memories=memories
            )
        case RealizableKETurbulence():
            return RealizableTransport(
                model, scheme, solution, operators=operators, memories=memories
            )
        case SpalartAllmarasTurbulence():
            return SpalartAllmarasTransport(
                model, scheme, solution, operators=operators, memories=memories
            )
        case _:
            raise ValueError(f"{model.model} transport is not implemented")
