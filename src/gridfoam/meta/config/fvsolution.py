"""Linear-solver, relaxation and pressure-velocity coupling settings."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Annotated, ClassVar, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    Discriminator,
    Field,
    FiniteFloat,
    Tag,
    TypeAdapter,
    field_validator,
    model_validator,
)

from gridfoam.meta.config.base import OpenFoamModel
from gridfoam.meta.config.patch_name import is_name_pattern
from gridfoam.meta.enums import (
    AgglomeratorType,
    NormType,
    PreconditionerType,
    SmootherType,
    SolverType,
)


# ---------------------------------------------------------------------------
# Solver configuration in FvSolution
# ---------------------------------------------------------------------------
class GamgControls(OpenFoamModel, frozen=True, extra="forbid"):
    """V-cycle controls for a GAMG solver or a GAMG preconditioner.

    ``smoother`` is ``weightedJacobi``.  ``omega`` scales that sweep
    and defaults to ``2/3``.
    Flat ``fvSolution`` keys are lifted here when the entry uses GAMG.
    """

    smoother: SmootherType = SmootherType.WEIGHTED_JACOBI
    omega: float = Field(default=2.0 / 3.0, gt=0.0, le=1.0)
    n_pre_sweeps: int | None = Field(default=None, ge=0, alias="nPreSweeps")
    pre_sweeps_level_multiplier: int = Field(
        default=1, ge=0, alias="preSweepsLevelMultiplier"
    )
    max_pre_sweeps: int = Field(default=4, ge=0, alias="maxPreSweeps")
    n_post_sweeps: int | None = Field(default=None, ge=0, alias="nPostSweeps")
    post_sweeps_level_multiplier: int = Field(
        default=1, ge=0, alias="postSweepsLevelMultiplier"
    )
    max_post_sweeps: int = Field(default=4, ge=0, alias="maxPostSweeps")
    n_finest_sweeps: int | None = Field(
        default=None, ge=0, alias="nFinestSweeps"
    )
    n_v_cycles: int = Field(default=2, ge=0, alias="nVcycles")
    scale_correction: bool | None = Field(default=None, alias="scaleCorrection")
    cache_agglomeration: bool = Field(default=True, alias="cacheAgglomeration")
    n_cells_in_coarsest_level: int | None = Field(
        default=None, ge=1, alias="nCellsInCoarsestLevel"
    )
    agglomerator: AgglomeratorType = AgglomeratorType.FACE_AREA_PAIR
    merge_levels: int | None = Field(default=None, ge=1, alias="mergeLevels")


_GAMG_FLAT_KEYS: frozenset[str] = frozenset(
    {
        name
        for field_name, field in GamgControls.model_fields.items()
        for name in (field_name, field.alias)
        if name is not None
    }
)


class SolverControlsBase(OpenFoamModel, frozen=True, extra="forbid"):
    """Convergence controls shared by every ``fvSolution`` solver entry."""

    tolerance: FiniteFloat = 1e-6
    rel_tol: FiniteFloat = Field(default=0.0, alias="relTol")
    norm_type: NormType = Field(default=NormType.L_1, alias="normType")
    min_iter: int = Field(default=0, ge=0, alias="minIter")
    max_iter: int = Field(default=1000, ge=0, alias="maxIter")


type KrylovSolverKind = Literal[
    SolverType.PCG,
    SolverType.PBICG,
    SolverType.PBICG_STAB,
]


class KrylovSolverConfig(SolverControlsBase, frozen=True):
    """PCG / PBiCG / PBiCGStab entry with a factorization preconditioner.

    ``preconditioner`` is ``none``, ``diagonal``, ``DIC``, ``DILU`` or
    ``FDIC``.  ``preconditioner GAMG`` is :class:`KrylovGamgConfig`.
    """

    solver: KrylovSolverKind
    preconditioner: Literal[
        PreconditionerType.NONE,
        PreconditionerType.DIAGONAL,
        PreconditionerType.DIC,
        PreconditionerType.DILU,
        PreconditionerType.FDIC,
    ] = PreconditionerType.NONE


class KrylovGamgConfig(SolverControlsBase, frozen=True):
    """PCG / PBiCGStab entry whose preconditioner is GAMG.

    The V-cycle, smoother and weighted Jacobi weight live on ``gamg``.
    PBiCG requires the transpose of the actual preconditioning operation;
    a V-cycle on the transposed system does not provide that operation.
    """

    solver: Literal[SolverType.PCG, SolverType.PBICG_STAB]
    preconditioner: Literal[PreconditionerType.GAMG] = PreconditionerType.GAMG
    gamg: GamgControls = Field(default_factory=GamgControls)


class SmoothSolverConfig(SolverControlsBase, frozen=True):
    """Iterated smoother used as a standalone linear solver.

    ``omega`` scales ``weightedJacobi`` and defaults to ``2/3``.
    """

    solver: Literal[SolverType.SMOOTH_SOLVER] = SolverType.SMOOTH_SOLVER
    smoother: SmootherType = SmootherType.WEIGHTED_JACOBI
    n_sweeps: int = Field(default=1, ge=1, alias="nSweeps")
    omega: float = Field(default=2.0 / 3.0, gt=0.0, le=1.0)


class GamgSolverConfig(SolverControlsBase, frozen=True):
    """Geometric-algebraic multigrid used as the linear solver.

    The V-cycle, smoother and weighted Jacobi weight live on ``gamg``.
    """

    solver: Literal[SolverType.GAMG] = SolverType.GAMG
    preconditioner: Literal[PreconditionerType.NONE] = PreconditionerType.NONE
    gamg: GamgControls = Field(default_factory=GamgControls)


class PyamgSolverConfig(SolverControlsBase, frozen=True):
    """Project ``PyAMG`` solver entry."""

    solver: Literal[SolverType.PYAMG] = SolverType.PYAMG


def _solver_variant(value: object) -> str:
    """Tag that selects one ``SolverConfig`` variant.

    PCG, PBiCG and PBiCGStab share a ``solver`` value, so the tag
    follows ``preconditioner`` for those entries.
    """
    if isinstance(value, KrylovGamgConfig):
        return "krylov-gamg"
    if isinstance(value, KrylovSolverConfig):
        return "krylov"
    if isinstance(value, BaseModel):
        solver = getattr(value, "solver", None)
        if isinstance(solver, str):
            return solver
        raise ValueError(f"unsupported solver config: {value!r}")
    if isinstance(value, Mapping):
        solver = value.get("solver")
        if solver in _KRYLOV_SOLVERS:
            preconditioner = value.get(
                "preconditioner", PreconditionerType.NONE
            )
            if preconditioner == PreconditionerType.GAMG:
                return "krylov-gamg"
            return "krylov"
        if isinstance(solver, str):
            return solver
    raise ValueError(f"unsupported solver config: {value!r}")


type SolverConfig = Annotated[
    (
        Annotated[KrylovSolverConfig, Tag("krylov")]
        | Annotated[KrylovGamgConfig, Tag("krylov-gamg")]
        | Annotated[SmoothSolverConfig, Tag("smoothSolver")]
        | Annotated[GamgSolverConfig, Tag("GAMG")]
        | Annotated[PyamgSolverConfig, Tag("PyAMG")]
    ),
    Discriminator(_solver_variant),
]
type KrylovConfig = KrylovSolverConfig | KrylovGamgConfig
type GamgCapableSolver = KrylovGamgConfig | GamgSolverConfig

_KRYLOV_SOLVERS: frozenset[str] = frozenset(
    {SolverType.PCG, SolverType.PBICG, SolverType.PBICG_STAB}
)


def _uses_gamg(data: Mapping[str, object]) -> bool:
    """Whether this entry's V-cycle controls belong under ``gamg``."""
    if data.get("solver") == SolverType.GAMG:
        return True
    return data.get("preconditioner") == PreconditionerType.GAMG


def _nest_flat_gamg_config_under_gamg(value: object) -> object:
    """Nest flat GAMG keys under ``gamg``.

    Case files write ``nVcycles`` and ``smoother`` beside ``solver``.
    Typed configs keep those fields on ``GamgControls``.  Entries that
    do not use GAMG keep their own keys, including ``smoothSolver``.
    """
    if not isinstance(value, Mapping) or not _uses_gamg(value):
        return value
    data = dict(value)
    raw = data.pop("gamg", {})
    gamg = (
        raw.model_dump(by_alias=False)
        if isinstance(raw, GamgControls)
        else dict(raw or {})
    )
    for key in _GAMG_FLAT_KEYS.intersection(data):
        gamg[key] = data.pop(key)
    if gamg:
        data["gamg"] = gamg
    return data


_SOLVER_ADAPTER: TypeAdapter[SolverConfig] = TypeAdapter(
    Annotated[
        SolverConfig,
        BeforeValidator(_nest_flat_gamg_config_under_gamg),
    ]
)


def parse_solver_config(value: object) -> SolverConfig:
    """Parse one linear-solver entry from ``fvSolution``.

    Accepts a flat dictionary, a nested typed mapping, or an
    already-built ``SolverConfig`` variant.

    Parameters
    ----------
    value : object
        Flat dictionary, nested typed mapping, or ``SolverConfig``.

    Returns
    -------
    SolverConfig
        The validated linear-solver entry.
    """
    return _SOLVER_ADAPTER.validate_python(value)


# ---------------------------------------------------------------------------
# PotentialFlow configuration in FvSolution
# ---------------------------------------------------------------------------
class PotentialFlowConfig(OpenFoamModel, frozen=True, extra="forbid"):
    """Initial potential-flow solve that seeds ``U`` and ``phi``.

    ``PhiRefCell`` and ``PhiRefValue`` pin ``Phi`` when it has no
    fixed-value boundary. ``pRefCell`` and ``pRefValue`` do the
    same for the optional Euler pressure.
    """

    n_non_orthogonal_correctors: int = Field(
        default=0, ge=0, alias="nNonOrthogonalCorrectors"
    )
    phi_ref_cell: int | None = Field(default=None, ge=0, alias="PhiRefCell")
    phi_ref_value: FiniteFloat | None = Field(default=None, alias="PhiRefValue")
    p_ref_cell: int | None = Field(default=None, ge=0, alias="pRefCell")
    p_ref_value: FiniteFloat | None = Field(default=None, alias="pRefValue")


# ---------------------------------------------------------------------------
# Pressure-velocity coupling configuration in FvSolution
# ---------------------------------------------------------------------------
class RelaxationFactorsConfig(BaseModel, frozen=True, extra="forbid"):
    """Under-relaxation factors for fields and equation matrices."""

    fields: dict[str, FiniteFloat] = Field(default_factory=dict)
    equations: dict[str, FiniteFloat] = Field(default_factory=dict)


class ResidualControlEntry(OpenFoamModel, frozen=True, extra="forbid"):
    """Absolute / relative residual stop for one field.

    A bare number is the absolute tolerance.
    ``relTol`` compares the latest initial residual with the first
    iteration's value in the SIMPLE loop or PIMPLE time step; zero disables
    the relative criterion.
    """

    tolerance: FiniteFloat
    rel_tol: FiniteFloat = Field(default=0.0, alias="relTol")


def _residual_control_value(value: object) -> object:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    return {"tolerance": float(value)}


type ResidualControlMap = dict[
    str,
    Annotated[ResidualControlEntry, BeforeValidator(_residual_control_value)],
]


class SIMPLEAlgorithm(OpenFoamModel, frozen=True, extra="forbid"):
    """Steady pressure–velocity coupling (one outer iteration per step)."""

    # Iterations carry no time derivative; see FvSolutionConfig.steady.
    steady: ClassVar[bool] = True

    n_non_orthogonal_correctors: int = Field(
        default=0, ge=0, alias="nNonOrthogonalCorrectors"
    )
    residual_control: ResidualControlMap = Field(
        default_factory=dict, alias="residualControl"
    )
    consistent: bool = False
    momentum_predictor: bool = Field(default=True, alias="momentumPredictor")
    p_ref_cell: int | None = Field(default=None, ge=0, alias="pRefCell")
    p_ref_value: FiniteFloat | None = Field(default=None, alias="pRefValue")


class PISOAlgorithm(OpenFoamModel, frozen=True, extra="forbid"):
    """Transient pressure–velocity coupling with inner pressure correctors."""

    steady: ClassVar[bool] = False

    n_non_orthogonal_correctors: int = Field(
        default=0, ge=0, alias="nNonOrthogonalCorrectors"
    )
    n_correctors: int = Field(default=1, ge=1, alias="nCorrectors")
    momentum_predictor: bool = Field(default=True, alias="momentumPredictor")
    p_ref_cell: int | None = Field(default=None, ge=0, alias="pRefCell")
    p_ref_value: FiniteFloat | None = Field(default=None, alias="pRefValue")


class PIMPLEAlgorithm(OpenFoamModel, frozen=True, extra="forbid"):
    """Hybrid PISO–SIMPLE coupling with outer and inner correctors.

    ``transonic`` is accepted as ``false`` for OpenFOAM YAML; ``true``
    is rejected because this solver is incompressible.
    """

    steady: ClassVar[bool] = False

    n_non_orthogonal_correctors: int = Field(
        default=0, ge=0, alias="nNonOrthogonalCorrectors"
    )
    n_correctors: int = Field(default=1, ge=1, alias="nCorrectors")
    n_outer_correctors: int = Field(default=1, ge=1, alias="nOuterCorrectors")
    residual_control: ResidualControlMap = Field(
        default_factory=dict, alias="residualControl"
    )
    consistent: bool = False
    momentum_predictor: bool = Field(default=True, alias="momentumPredictor")
    ddt_corr: bool = Field(default=True, alias="ddtCorr")
    turb_on_final_iter_only: bool = Field(
        default=True, alias="turbOnFinalIterOnly"
    )
    transonic: bool = False
    p_ref_cell: int | None = Field(default=None, ge=0, alias="pRefCell")
    p_ref_value: FiniteFloat | None = Field(default=None, alias="pRefValue")

    @model_validator(mode="before")
    @classmethod
    def _check_outer_correctors(cls, value: object) -> object:
        if isinstance(value, Mapping) and "nOuterCorrector" in value:
            raise ValueError("use nOuterCorrectors in place of nOuterCorrector")
        return value

    @field_validator("transonic")
    @classmethod
    def _incompressible(cls, value: bool) -> bool:
        if value:
            raise ValueError("transonic PIMPLE is not supported")
        return value


# ---------------------------------------------------------------------------
# FvSolution configuration
# ---------------------------------------------------------------------------
class FvSolutionConfig(OpenFoamModel, frozen=True):
    """Select linear solvers and pressure–velocity coupling in ``fvSolution``.

    Choose one coupling algorithm for ``incompressibleFlow``. Omit all
    three for the ``equations`` application.

    Attributes
    ----------
    solvers : dict of str to SolverConfig
        Solver settings indexed by field name or regular expression.
    SIMPLE : SIMPLEAlgorithm or None
        Steady iterations and residual stopping criteria.
    PISO : PISOAlgorithm or None
        Pressure corrections within each transient step.
    PIMPLE : PIMPLEAlgorithm or None
        Outer iterations and pressure corrections within a transient step.
    relaxation_factors : RelaxationFactorsConfig
        Field and equation relaxation settings (``relaxationFactors``).
    potential_flow : PotentialFlowConfig or None
        Optional potential-flow initialization (``potentialFlow``).
    adjust_phi : bool
        Balance adjustable outflow before the pressure solve (``adjustPhi``)
        when pressure lacks a fixed-value patch.
    """

    solvers: dict[str, SolverConfig]
    SIMPLE: SIMPLEAlgorithm | None = None
    PISO: PISOAlgorithm | None = None
    PIMPLE: PIMPLEAlgorithm | None = None
    relaxation_factors: RelaxationFactorsConfig = Field(
        default_factory=RelaxationFactorsConfig, alias="relaxationFactors"
    )
    potential_flow: PotentialFlowConfig | None = Field(
        default=None, alias="potentialFlow"
    )
    adjust_phi: bool = Field(default=True, alias="adjustPhi")

    @property
    def algorithm(
        self,
    ) -> SIMPLEAlgorithm | PISOAlgorithm | PIMPLEAlgorithm | None:
        """The selected pressure–velocity algorithm, if any.

        Returns
        -------
        SIMPLEAlgorithm or PISOAlgorithm or PIMPLEAlgorithm or None
            ``None`` for a case that drives the loop itself.
        """
        for option in (self.SIMPLE, self.PISO, self.PIMPLE):
            if option is not None:
                return option
        return None

    @property
    def steady(self) -> bool:
        """Whether the selected algorithm iterates without time derivatives.

        The one place the runner learns whether a case is steady. A new
        algorithm declares its own ``steady`` class attribute.

        Returns
        -------
        bool
            ``True`` for SIMPLE; ``False`` for transient algorithms and
            for a case without a pressure–velocity algorithm.
        """
        algorithm = self.algorithm
        return algorithm is not None and algorithm.steady

    @model_validator(mode="after")
    def _at_most_one_algorithm(self) -> FvSolutionConfig:
        selected = sum(
            option is not None
            for option in (self.SIMPLE, self.PISO, self.PIMPLE)
        )
        if selected > 1:
            raise ValueError(
                "fvSolution may set only one of SIMPLE, PISO or PIMPLE"
            )
        return self

    @field_validator("solvers", mode="before")
    @classmethod
    def _parse_solvers(
        cls, value: Mapping[str, object] | None
    ) -> dict[str, SolverConfig]:
        if value is None:
            return {}
        return {key: parse_solver_config(entry) for key, entry in value.items()}

    def solver(self, name: str, *, final: bool = False) -> SolverConfig:
        """Find the linear solver settings for a field.

        Parameters
        ----------
        name : str
            Field name. An exact match takes precedence over the first
            regular expression matching the full name.
        final : bool, optional
            Try ``<name>Final`` before ``name`` on the last correction.

        Returns
        -------
        SolverConfig
            Settings for the first successful lookup.

        Raises
        ------
        KeyError
            No entry matches the requested field.
        """
        sought = f"{name}Final" if final else name
        found = self._find_solver(sought)
        if found is None and final:
            found = self._find_solver(name)
        if found is None:
            raise KeyError(f"solver configuration for {sought!r} not found")
        return found

    def _find_solver(self, name: str) -> SolverConfig | None:
        if name in self.solvers:
            return self.solvers[name]
        for key, entry in self.solvers.items():
            if is_name_pattern(key) and re.fullmatch(key, name):
                return entry
        return None
