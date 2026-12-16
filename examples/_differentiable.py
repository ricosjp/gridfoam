"""Finite-iteration SIMPLE objectives shared by optimization examples.

Autograd differentiates every executed SIMPLE iteration, including heat.
This is distinct from the converged, model-free fixed-point adjoint shown
in ``examples/optimize/simple_fixed_point.py``. Grid and configuration are
cached; fields and parameter-dependent boundary conditions are rebuilt
per call.
"""

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

from torch import Tensor

from gridfoam.algorithm import CouplingState, Simple, StepTime
from gridfoam.algorithm.coupling.energy import (
    BoussinesqBuoyancy,
    BoussinesqEnergy,
)
from gridfoam.algorithm.coupling.interfaces import IBodyForce, ICoupledStage
from gridfoam.boundary.conditions.basic import ZeroGradientBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.equation.context import SolverContext
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import GridfoamConfig, load_config
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.config.property import NewtonianTransportConfig
from gridfoam.meta.config.regions import (
    BoxRegionConfig,
    RegionQueryConfig,
    RegionStatisticsConfig,
)
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import (
    ALPHA_EFF,
    P_RGH,
    PRESSURE,
    TEMPERATURE,
    VELOCITY,
    FieldName,
    field_name,
)
from gridfoam.meta.term_names import EquationKey, TermName, laplacian_name
from gridfoam.physics.flow.viscosity import kinematic_viscosity
from gridfoam.post.regions import RegionEvaluator
from gridfoam.runner.fields import create_fields, initialize_flow
from gridfoam.runner.mesh import CaseMesh


def probe(
    field: str,
    lower: tuple[float, float, float],
    upper: tuple[float, float, float],
    *,
    name: str = "probe",
) -> RegionStatisticsConfig:
    """Volume-weighted mean of a field in a box of cell centers."""
    return RegionStatisticsConfig(
        queries={
            name: RegionQueryConfig(
                field=field, region=BoxRegionConfig(lower=lower, upper=upper)
            ),
        }
    )


@lru_cache(maxsize=16)
def _case(path: Path) -> tuple[GridfoamConfig, IGrid]:
    config = load_config(path)
    return config, CaseMesh.from_config(config).grid


def solve(
    case: Path,
    regions: RegionStatisticsConfig,
    *,
    iterations: int,
    dirichlet: Mapping[FieldName, Mapping[PatchName, Tensor]] | None = None,
    operators: Mapping[tuple[EquationKey, TermName], Tensor] | None = None,
    nu: Tensor | None = None,
    pr: Tensor | None = None,
) -> Tensor:
    """Evaluate the first probe after exactly ``iterations`` SIMPLE steps.

    ``dirichlet`` replaces ``fixedValue`` boundary data and keeps the
    tensor's gradient. ``operators`` scales assembled terms. ``nu`` scales
    the case viscosity. ``pr`` scales the temperature Laplacian by
    ``Pr_case / pr``, which replaces ``nu / Pr`` when the flow is laminar.

    Linear solves use their implicit derivative; the outer SIMPLE loop is
    unrolled. Memory therefore grows with the number of outer iterations.
    No field snapshots, VTK or diagnostic CSVs are written.
    """
    if iterations < 1:
        raise ValueError("iterations must be positive")
    config, grid = _case(case.resolve())
    sim = config.simulator
    simple = sim.fv_solution.SIMPLE
    properties = sim.flow_properties
    if simple is None or properties is None:
        raise ValueError("these examples require laminar SIMPLE")
    if properties.turbulence.type.value != "laminar":
        raise ValueError("these examples require laminar SIMPLE")
    if sim.equations or properties.radiation is not None:
        raise ValueError(
            "these examples do not advance extra equations or radiation"
        )
    fields = create_fields(grid, sim.conditions, dirichlet=dirichlet)
    pressure_name = P_RGH if P_RGH in fields else PRESSURE
    fields, phi = initialize_flow(fields, pressure_name)
    if TEMPERATURE in fields:
        fields[TEMPERATURE] = correct_boundary(fields[TEMPERATURE])
    scheme = FvDiscretization(sim.fv_schemes)
    weights = {} if operators is None else dict(operators)
    heat = properties.boussinesq
    if pr is not None:
        if heat is None:
            raise ValueError("Pr requires a Boussinesq case")
        key = (
            EquationName.TEMPERATURE,
            laplacian_name(TEMPERATURE, ALPHA_EFF),
        )
        scale = heat.pr / pr
        weights[key] = weights[key] * scale if key in weights else scale
    context = SolverContext(scheme, SolverProvider(sim.fv_solution), weights)
    body_forces: tuple[IBodyForce, ...] = ()
    coupled: tuple[ICoupledStage, ...] = ()
    if heat is not None:
        body_forces = (BoussinesqBuoyancy(context, heat),)
        coupled = (BoussinesqEnergy(context, heat),)
    algorithm = Simple.from_config(
        context, simple, body_forces=body_forces, coupled=coupled
    )
    for _ in range(iterations):
        viscosity = _viscosity(properties.transport, fields[VELOCITY], grid, nu)
        flow = (VELOCITY, pressure_name)
        state = CouplingState(
            fields[VELOCITY],
            fields[pressure_name],
            phi,
            viscosity,
            fields={n: f for n, f in fields.items() if n not in flow},
        )
        result = algorithm.step(state, StepTime.steady())
        if any(not record.performance.converged for record in result.records):
            raise RuntimeError("SIMPLE linear solve did not converge")
        state = result.state
        fields.update(state.fields)
        fields[VELOCITY] = state.velocity
        fields[pressure_name] = state.pressure
        phi = state.phi
    return next(iter(RegionEvaluator(grid, regions).evaluate(fields).values()))


def _viscosity(
    transport: object,
    velocity: CellField,
    grid: IGrid,
    nu: Tensor | None,
) -> CellField:
    """Case viscosity, scaled when a differentiable ``nu`` is supplied."""
    if not isinstance(transport, NewtonianTransportConfig):
        raise ValueError("these examples require Newtonian transport")
    viscosity = kinematic_viscosity(transport, velocity)
    if nu is not None:
        viscosity = viscosity.with_data(viscosity.data * (nu / transport.nu))
    return correct_boundary(
        viscosity.with_boundary_conditions(
            {patch: ZeroGradientBC() for patch in grid.patches}
        )
    ).with_name(field_name("nuEff"))
