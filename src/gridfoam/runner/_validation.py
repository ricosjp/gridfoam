"""Read and validate numerical case settings shared by runner entry points."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import torch

from gridfoam.fv.interfaces import IDiscretization
from gridfoam.linalg.interfaces import ISolverProvider
from gridfoam.meta.config import ConditionConfig, GridfoamConfig
from gridfoam.meta.config.case import load_config
from gridfoam.meta.enums import DdtScheme
from gridfoam.meta.field_names import (
    R_DELTA_T,
    FieldName,
)
from gridfoam.runner.physics_modules.interfaces import (
    FieldRequirement,
    IPhysicsModule,
)
from gridfoam.runner.physics_modules.selection import select_modules
from gridfoam.utils.dimensions import (
    assert_compatible,
    dimless,
    dimTime,
)

type CaseSource = str | Path | GridfoamConfig


def read_config(source: CaseSource) -> GridfoamConfig:
    """Read YAML or revalidate a config; embedded paths stay relative to cwd.

    A config object is validated again because ``model_copy(update=...)``
    skips pydantic validation, and the schema holds every check that the
    case file alone decides.

    Parameters
    ----------
    source : str or Path or GridfoamConfig
        YAML path, or a configuration to validate again.

    Returns
    -------
    GridfoamConfig
        Loaded case, with embedded paths kept relative to the working
        directory.
    """
    if isinstance(source, GridfoamConfig):
        return GridfoamConfig.model_validate(source.model_dump(by_alias=True))
    return load_config(source)


def validate_case(config: GridfoamConfig, scheme: IDiscretization) -> None:
    """Check field shapes, dimensions and solvers of a parsed case.

    Structural rules (algorithm choice, reserved names, flux names) are
    enforced when the YAML is loaded. This pass checks what each
    physics module declares in ``fields``, and needs the discretization
    to detect ``localEuler`` and to look up linear solvers.

    Parameters
    ----------
    config : GridfoamConfig
        Case whose fields, equations and solvers are checked.
    scheme : IDiscretization
        Discretization used to detect ``localEuler`` time schemes.

    Raises
    ------
    ValueError
        A field shape, dimension, equation or solver requirement is not
        met.
    """
    validate_modules(config, scheme, select_modules(config))


def validate_modules(
    config: GridfoamConfig,
    scheme: IDiscretization,
    modules: Iterable[IPhysicsModule],
    *,
    solution: ISolverProvider | None = None,
) -> None:
    """Check the fields and solvers that ``modules`` declare.

    Parameters
    ----------
    config : GridfoamConfig
        Case whose conditions and solvers must meet the declarations.
    scheme : IDiscretization
        Discretization used to detect ``localEuler`` time schemes.
    modules : iterable of IPhysicsModule
        Modules whose :meth:`~IPhysicsModule.fields` are checked.
    solution : ISolverProvider, optional
        Look up solvers in the supplied provider when it replaces the
        configured solver table.

    Raises
    ------
    ValueError
        A field shape, dimension or solver requirement is not met.
    """
    configured = config.simulator.fv_solution
    solvers = configured if solution is None else solution
    conditions = config.simulator.conditions
    transient_fields: set[FieldName] = set()
    for module in modules:
        for name, requirement in module.fields().items():
            _require_field(conditions, name, requirement)
            if requirement.solved:
                solvers.solver(name)
            if requirement.transient:
                transient_fields.add(name)
    if not configured.steady:
        for name in transient_fields:
            if scheme.ddt_scheme(name).scheme is DdtScheme.LOCAL_EULER:
                _require_field(
                    conditions,
                    R_DELTA_T,
                    FieldRequirement(dimless / dimTime, ()),
                )


def _require_field(
    conditions: Mapping[str, ConditionConfig],
    name: FieldName,
    requirement: FieldRequirement,
) -> None:
    """Require fields with a shape and check dimensions on optional fields."""
    condition = conditions.get(name)
    shape = requirement.shape
    if condition is None:
        if shape is not None:
            raise ValueError(f"conditions must include {name}")
        return
    if (
        shape is not None
        and tuple(torch.as_tensor(condition.internal).shape) != shape
    ):
        raise ValueError(
            f"{name}: internal value must have component shape {shape}"
        )
    if requirement.dimension is not None:
        assert_compatible(condition.dimension, requirement.dimension, name)
