"""Build a preconditioner from a Krylov ``fvSolution`` entry.

Solver construction stays in :mod:`gridfoam.linalg.solve` with the
solver classes. This module does not import those classes, so
:mod:`gridfoam.linalg.gamg` can import the preconditioner implementations
without a cycle. The contracts live in :mod:`gridfoam.linalg.interfaces`.
"""

from __future__ import annotations

from typing import assert_never, final, override

from gridfoam.fv.matrix import FvMatrix
from gridfoam.linalg.gamg import GamgPreconditioner
from gridfoam.linalg.interfaces import IPreconditioner, IPreconditionerFactory
from gridfoam.linalg.ldu import LduSystem
from gridfoam.linalg.preconditioner import (
    DiagonalPreconditioner,
    DicPreconditioner,
    DiluPreconditioner,
    FdicPreconditioner,
    NoPreconditioner,
)
from gridfoam.meta.config.fvsolution import KrylovConfig, KrylovGamgConfig
from gridfoam.meta.enums import PreconditionerType


@final
class PreconditionerFactory(IPreconditionerFactory):
    """Build the preconditioner selected by a Krylov ``fvSolution`` entry."""

    @override
    def make(
        self, system: LduSystem, matrix: FvMatrix, config: KrylovConfig
    ) -> IPreconditioner:
        """Build the preconditioner for one scalar Krylov system.

        Parameters
        ----------
        system : LduSystem
            Scalar matrix the selected preconditioner is built from.
        matrix : FvMatrix
            Field matrix forwarded when ``config`` is
            :class:`KrylovGamgConfig`.
        config : KrylovConfig
            A :class:`KrylovGamgConfig` selects GAMG, and every other
            entry selects ``config.preconditioner``.

        Returns
        -------
        IPreconditioner
            Preconditioner for ``system``.
        """
        if isinstance(config, KrylovGamgConfig):
            return GamgPreconditioner(system, matrix, config)
        match config.preconditioner:
            case PreconditionerType.NONE:
                return NoPreconditioner()
            case PreconditionerType.DIAGONAL:
                return DiagonalPreconditioner(system)
            case PreconditionerType.DIC:
                return DicPreconditioner(system)
            case PreconditionerType.DILU:
                return DiluPreconditioner(system)
            case PreconditionerType.FDIC:
                return FdicPreconditioner(system)
            case _:
                assert_never(config.preconditioner)
