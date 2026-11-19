"""How one turbulence closure is assembled from its configuration.

A :class:`TurbulenceClosure` is the value the registry stores for each
configuration class. It names the closure's setup metadata, its ``nut``
formula and the model that solves it, and wires them together; it is the
only place a concrete turbulence class is chosen.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import final

from gridfoam.equation.context import SolverContext
from gridfoam.meta.config.property import TurbulenceConfig
from gridfoam.physics.turbulence.closure import IEddyViscosity
from gridfoam.physics.turbulence.models import TurbulenceModelInfo
from gridfoam.physics.turbulence.transport.interfaces import ITurbulenceModel
from gridfoam.physics.turbulence.transport.updater import EddyViscosityUpdater

# The configuration class a closure accepts.
type ConfigClass[C: TurbulenceConfig] = type[C]


@final
@dataclass(frozen=True)
class TurbulenceClosure[C: TurbulenceConfig]:
    """Factory of one closure, keyed in the registry by ``config_type``.

    Attributes
    ----------
    config_type : ConfigClass
        Configuration class this closure accepts.
    info : TurbulenceModelInfo
        Transported fields, their dimensions and the term names.
    eddy_viscosity : callable
        Builds the ``nut`` formula from the configuration.
    model : callable
        Builds the model from the configuration, the solver context and
        the eddy-viscosity updater it delegates to.
    """

    config_type: ConfigClass[C]
    info: TurbulenceModelInfo
    eddy_viscosity: Callable[[C], IEddyViscosity]
    model: Callable[[C, SolverContext, EddyViscosityUpdater], ITurbulenceModel]

    def narrow(self, config: TurbulenceConfig) -> C:
        """Return ``config`` typed as this closure's configuration.

        Parameters
        ----------
        config : TurbulenceConfig
            Configuration looked up by its concrete class.

        Returns
        -------
        C
            The same configuration.

        Raises
        ------
        TypeError
            ``config`` belongs to another closure.
        """
        if not isinstance(config, self.config_type):
            raise TypeError(
                f"{type(config).__name__} is not {self.config_type.__name__}"
            )
        return config

    def updater(
        self, config: TurbulenceConfig, context: SolverContext
    ) -> EddyViscosityUpdater:
        """Eddy-viscosity updater of this closure.

        Parameters
        ----------
        config : TurbulenceConfig
            Configuration of this closure.
        context : SolverContext
            Discretisation used for ``grad(U)``.

        Returns
        -------
        EddyViscosityUpdater
            Updater bound to this closure's ``nut`` formula.
        """
        return EddyViscosityUpdater(
            config,
            context,
            self.eddy_viscosity(self.narrow(config)),
            needs_gradient=self.info.needs_gradient,
        )

    def build(
        self, config: TurbulenceConfig, context: SolverContext
    ) -> ITurbulenceModel:
        """Assemble the model of this closure.

        Parameters
        ----------
        config : TurbulenceConfig
            Configuration of this closure.
        context : SolverContext
            Discretisation, solvers, term weights and time histories.

        Returns
        -------
        ITurbulenceModel
            The wired model.
        """
        narrowed = self.narrow(config)
        return self.model(narrowed, context, self.updater(config, context))
