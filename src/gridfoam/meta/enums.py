"""Named choices for meshes, fields, numerical schemes and models."""

from __future__ import annotations

from enum import StrEnum, auto

import torch
from fluxel import CoordinateType, Direction


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
class DeviceType(StrEnum):
    """Torch device named in the simulator control dictionary."""

    CPU = auto()
    CUDA = auto()

    def to_torch(self) -> torch.device:
        """``torch.device`` named by this member."""
        return torch.device(self.value)


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
class ApplicationType(StrEnum):
    """Which physics package advances the case.

    ``incompressibleFlow`` couples ``U`` and ``p`` with SIMPLE, PISO or
    PIMPLE and runs the user equations around that coupling.
    ``equations`` runs only the user equations (heat conduction /
    scalar transport style) and has no flux unless one is added.
    """

    INCOMPRESSIBLE_FLOW = "incompressibleFlow"
    EQUATIONS = "equations"


# ---------------------------------------------------------------------------
# Mesh
# ---------------------------------------------------------------------------
class CoordinateSystem(StrEnum):
    """Coordinate system of the generated domain."""

    CARTESIAN = auto()
    CYLINDRICAL = auto()

    @classmethod
    def from_coordinate_type(cls, coordinate_type: int) -> CoordinateSystem:
        """Return the system matching a Fluxel ``CoordinateType`` code.

        Parameters
        ----------
        coordinate_type : int
            Fluxel ``CoordinateType`` code.

        Returns
        -------
        CoordinateSystem
            Cartesian or cylindrical system for that code.

        Raises
        ------
        ValueError
            When the code is neither Cartesian nor cylindrical.
        """
        match coordinate_type:
            case CoordinateType.Cartesian:
                return CoordinateSystem.CARTESIAN
            case CoordinateType.Cylindrical:
                return CoordinateSystem.CYLINDRICAL
            case _:
                raise ValueError(f"Invalid coordinate type: {coordinate_type}")


class BoundaryKind(StrEnum):
    """Where a boundary face lies.

    ``DOMAIN`` is a face of the background box. ``IMMERSED`` is a face cut
    by the immersed surface.
    """

    DOMAIN = auto()
    IMMERSED = auto()


class ImmersedBoundaryMethodType(StrEnum):
    """Immersed-boundary treatment of cut cells."""

    AXIS_PROJECTED = auto()
    GHOST_CELL = auto()


class MeshMotion(StrEnum):
    """Whether the immersed boundary moves between time steps."""

    STATIC = auto()
    DYNAMIC = auto()


class DomainBoundaryPatch(StrEnum):
    """The six axis-aligned faces of the background box.

    The value is the user-facing token.  The ``domain:`` prefix keeps
    these tokens out of the mesh-label namespace.
    """

    X_MINUS = "domain:xMinus"
    X_PLUS = "domain:xPlus"
    Y_MINUS = "domain:yMinus"
    Y_PLUS = "domain:yPlus"
    Z_MINUS = "domain:zMinus"
    Z_PLUS = "domain:zPlus"

    @property
    def direction_id(self) -> int:
        """Fluxel direction id (``axis * 2 + (1 if plus else 0)``)."""
        return _DIRECTION[self].value


_DIRECTION = {
    DomainBoundaryPatch.X_MINUS: Direction.XMinus,
    DomainBoundaryPatch.X_PLUS: Direction.XPlus,
    DomainBoundaryPatch.Y_MINUS: Direction.YMinus,
    DomainBoundaryPatch.Y_PLUS: Direction.YPlus,
    DomainBoundaryPatch.Z_MINUS: Direction.ZMinus,
    DomainBoundaryPatch.Z_PLUS: Direction.ZPlus,
}


class FaceSide(StrEnum):
    """Adjacent cell that a boundary contribution belongs to.

    Domain boundary sides use ``OWNER`` only. An axis-projected immersed
    face has an ``OWNER`` side and a ``NEIGHBOUR`` side.
    """

    OWNER = auto()
    NEIGHBOUR = auto()


# ---------------------------------------------------------------------------
# ControlDict
# ---------------------------------------------------------------------------
class PrecisionType(StrEnum):
    """Floating-point precision of the case tensors."""

    FLOAT32 = auto()
    FLOAT64 = auto()

    def to_torch(self) -> torch.dtype:
        """``torch.float32`` or ``torch.float64``."""
        return torch.float32 if self is PrecisionType.FLOAT32 else torch.float64


class WriteControl(StrEnum):
    """When the time loop writes field samples.

    ``timeStep`` counts completed steps; ``runTime`` / ``adjustableRunTime``
    use simulation time (the latter may shorten ``deltaT`` to land on
    write times). ``clockTime`` and ``cpuTime`` are not write controls
    here.
    """

    TIME_STEP = "timeStep"
    RUN_TIME = "runTime"
    ADJUSTABLE_RUN_TIME = "adjustableRunTime"
    CLOCK_TIME = "clockTime"
    CPU_TIME = "cpuTime"


# ---------------------------------------------------------------------------
# FvSchemes
# ---------------------------------------------------------------------------
class DdtScheme(StrEnum):
    """Time discretisation named in ``ddtSchemes``.

    ``Euler`` is first-order transient; ``backward`` is second-order;
    ``steadyState`` drops the time term. ``CrankNicolson`` is followed by
    an off-centering coefficient in ``[0, 1]``. ``localEuler`` is local
    time-stepping and stands alone.
    """

    EULER = "Euler"
    BACKWARD = "backward"
    STEADY_STATE = "steadyState"
    CRANK_NICOLSON = "CrankNicolson"
    LOCAL_EULER = "localEuler"


class GradScheme(StrEnum):
    """Cell-centred gradient scheme named in ``gradSchemes``.

    ``Gauss linear`` is the usual finite-volume gradient.
    ``leastSquares`` stands alone. ``cellLimited`` wraps one of those
    schemes and a coefficient in ``[0, 1]``.
    """

    GAUSS_LINEAR = "Gauss linear"
    LEAST_SQUARES = "leastSquares"
    CELL_LIMITED = "cellLimited"


class DivScheme(StrEnum):
    """Convection / divergence scheme named in ``divSchemes``.

    ``Gauss`` is the discretisation. ``limitedLinear`` is followed by a
    coefficient. ``cubic``, ``linearUpwind`` and ``LUST`` are followed by
    a gradient scheme. A ``V`` suffix selects the vector TVD ratio
    (``limitedLinearV``, ``vanLeerV``, ``MinmodV``, ``SuperBeeV``).
    ``Gauss Koren`` / ``Gauss KorenV`` use the Koren limiter in the same
    assembly.
    """

    GAUSS_LINEAR = "Gauss linear"
    GAUSS_CUBIC = "Gauss cubic"
    GAUSS_UPWIND = "Gauss upwind"
    GAUSS_LINEAR_UPWIND = "Gauss linearUpwind"
    GAUSS_LUST = "Gauss LUST"
    GAUSS_LIMITED_LINEAR = "Gauss limitedLinear"
    GAUSS_LIMITED_LINEAR_V = "Gauss limitedLinearV"
    GAUSS_VAN_LEER = "Gauss vanLeer"
    GAUSS_VAN_LEER_V = "Gauss vanLeerV"
    GAUSS_MINMOD = "Gauss Minmod"
    GAUSS_MINMOD_V = "Gauss MinmodV"
    GAUSS_SUPERBEE = "Gauss SuperBee"
    GAUSS_SUPERBEE_V = "Gauss SuperBeeV"
    GAUSS_KOREN = "Gauss Koren"
    GAUSS_KOREN_V = "Gauss KorenV"

    def is_vector_form(self) -> bool:
        """Whether ``r`` is the ``NVDVTVDV`` vector ratio.

        The interpolation name ends with ``V``, as in ``vanLeerV``.
        """
        return self.value.split()[1].endswith("V")

    def needs_flux(self) -> bool:
        """Whether the scheme reads the face flux ``phi``."""
        return self not in (DivScheme.GAUSS_LINEAR, DivScheme.GAUSS_CUBIC)

    def is_limited(self) -> bool:
        """Whether the face value blends central and upwind with a limiter."""
        return self.needs_flux() and self not in (
            DivScheme.GAUSS_UPWIND,
            DivScheme.GAUSS_LINEAR_UPWIND,
            DivScheme.GAUSS_LUST,
        )

    def needs_grad(self) -> bool:
        """Whether the scheme line names a gradient scheme after it."""
        return self in (
            DivScheme.GAUSS_LINEAR_UPWIND,
            DivScheme.GAUSS_LUST,
        )

    def takes_coeff(self) -> bool:
        """Whether ``limitedLinear`` is followed by a coefficient."""
        return self in (
            DivScheme.GAUSS_LIMITED_LINEAR,
            DivScheme.GAUSS_LIMITED_LINEAR_V,
        )


class SnGradScheme(StrEnum):
    """Surface-normal gradient scheme named in ``snGradSchemes``.

    ``orthogonal`` uses the cell-centre delta coefficient.
    ``uncorrected`` uses the non-orthogonal delta coefficient. Neither
    adds an explicit correction. ``corrected`` adds the correction from
    the interpolated gradient. ``limited <scheme> <coeff>`` (or
    ``limited <coeff>``, which selects ``corrected``) blends that
    correction with a coefficient in ``[0, 1]``. Face-vertex and
    polynomial-fit schemes are omitted: the octree stores cells and
    faces, not a point mesh.
    """

    ORTHOGONAL = "orthogonal"
    UNCORRECTED = "uncorrected"
    CORRECTED = "corrected"
    LIMITED = "limited"

    def is_corrected(self) -> bool:
        """Whether the scheme adds an explicit non-orthogonal correction."""
        return self not in (
            SnGradScheme.ORTHOGONAL,
            SnGradScheme.UNCORRECTED,
        )


class LaplacianScheme(StrEnum):
    """Diffusion scheme ``Gauss <interp> <snGrad>`` in ``laplacianSchemes``.

    ``Gauss`` is the discretisation. The next word interpolates the
    diffusivity: ``linear``, or ``harmonic`` when it jumps between cells.
    The last word is an ``SnGradScheme``. ``limited`` is followed on
    the scheme line by its coefficient, which is not part of this name.
    """

    GAUSS_LINEAR_ORTHOGONAL = "Gauss linear orthogonal"
    GAUSS_LINEAR_UNCORRECTED = "Gauss linear uncorrected"
    GAUSS_LINEAR_CORRECTED = "Gauss linear corrected"
    GAUSS_LINEAR_LIMITED = "Gauss linear limited"
    GAUSS_HARMONIC_ORTHOGONAL = "Gauss harmonic orthogonal"
    GAUSS_HARMONIC_UNCORRECTED = "Gauss harmonic uncorrected"
    GAUSS_HARMONIC_CORRECTED = "Gauss harmonic corrected"
    GAUSS_HARMONIC_LIMITED = "Gauss harmonic limited"

    @property
    def sn_grad(self) -> SnGradScheme:
        """Surface-normal scheme named at the end of the entry."""
        return SnGradScheme(self.value.split()[-1])

    def is_harmonic(self) -> bool:
        """Whether the diffusivity interpolation is ``harmonic``."""
        return self.value.split()[1] == "harmonic"

    def is_corrected(self) -> bool:
        """Whether the surface-normal scheme adds an explicit correction."""
        return self.sn_grad.is_corrected()


# ---------------------------------------------------------------------------
# FvSolution
# ---------------------------------------------------------------------------
class SolverType(StrEnum):
    """Linear solver selected in an ``fvSolution`` solver entry.

    Krylov methods (``PCG``, ``PBiCG``, ``PBiCGStab``), multigrid
    (``GAMG``), iterated smoothers (``smoothSolver``), and this
    project's algebraic multigrid (``PyAMG``).
    """

    PCG = "PCG"
    PBICG = "PBiCG"
    PBICG_STAB = "PBiCGStab"
    GAMG = "GAMG"
    SMOOTH_SOLVER = "smoothSolver"
    PYAMG = "PyAMG"


class SolverGradMode(StrEnum):
    """How one linear solve contributes to the autograd graph.

    ``adjoint`` solves on detached values and attaches one transposed
    solve. ``unrolled`` records a Krylov iteration. The initial guess
    is not differentiated in either mode.
    """

    ADJOINT = "adjoint"
    UNROLLED = "unrolled"


class PreconditionerType(StrEnum):
    """Preconditioner paired with a Krylov ``fvSolution`` solver.

    ``none`` / ``diagonal`` are Jacobi-style; ``DIC`` / ``FDIC`` /
    ``DILU`` are incomplete factorisations; ``GAMG`` runs V-cycles.
    """

    NONE = "none"
    DIAGONAL = "diagonal"
    DIC = "DIC"
    DILU = "DILU"
    FDIC = "FDIC"
    GAMG = "GAMG"


class AgglomeratorType(StrEnum):
    """How GAMG pairs fine cells into a coarser level.

    ``faceAreaPair`` (default) weights by face area; ``algebraicPair``
    weights each face by ``max(|upper|, |lower|)``.
    """

    FACE_AREA_PAIR = "faceAreaPair"
    ALGEBRAIC_PAIR = "algebraicPair"


class SmootherType(StrEnum):
    """Smoother used by ``smoothSolver`` or inside a GAMG V-cycle.

    ``weightedJacobi`` adds a scaled Jacobi step on every cell at once,
    ``psi + omega D^{-1}(source - A psi)``.  The same sweep is also
    called damped Jacobi.  ``omega`` defaults to ``2/3``.
    """

    WEIGHTED_JACOBI = "weightedJacobi"


class NormType(StrEnum):
    """Residual norm of a ``SolverConfig`` convergence test.

    ``L_1`` is the default (sum of absolute residuals). ``L_2`` is the
    Euclidean norm. ``L_inf`` uses the largest cell residual.
    """

    L_1 = auto()
    L_2 = auto()
    L_inf = auto()


# ---------------------------------------------------------------------------
# Boundary conditions
# ---------------------------------------------------------------------------
class BoundaryConditionType(StrEnum):
    """Implemented patch condition kinds for cell fields.

    Basics cover Dirichlet / Neumann / empty / slip; flow helpers cover
    inlet–outlet and total pressure; wall functions set near-wall
    turbulence and heat transfer. ``fixedGradient`` carries a prescribed
    outward gradient; ``slip`` is impermeable; ``noSlip`` is fixed zero
    velocity.
    """

    FIXED_VALUE = "fixedValue"
    FIXED_GRADIENT = "fixedGradient"
    ZERO_GRADIENT = "zeroGradient"
    CALCULATED = "calculated"
    EMPTY = "empty"
    SLIP = "slip"
    NO_SLIP = "noSlip"
    INLET_OUTLET = "inletOutlet"
    PRESSURE_INLET_OUTLET_VELOCITY = "pressureInletOutletVelocity"
    FIXED_FLUX_PRESSURE = "fixedFluxPressure"
    TOTAL_PRESSURE = "totalPressure"
    NUT_K_WALL_FUNCTION = "nutkWallFunction"
    KQR_WALL_FUNCTION = "kqRWallFunction"
    EPSILON_WALL_FUNCTION = "epsilonWallFunction"
    OMEGA_WALL_FUNCTION = "omegaWallFunction"
    NUT_U_SPALDING_WALL_FUNCTION = "nutUSpaldingWallFunction"
    EXTERNAL_WALL_HEAT_FLUX_TEMPERATURE = "externalWallHeatFluxTemperature"
    ALPHAT_WALL_FUNCTION = "alphatWallFunction"
    MARSHAK_RADIATION = "MarshakRadiation"


class ExternalWallHeatFluxMode(StrEnum):
    """How an external-wall temperature condition is specified.

    ``power`` uses total heat ``Q``; ``flux`` uses surface flux ``q``;
    ``coefficient`` uses HTC ``h`` and ambient ``Ta``.
    """

    POWER = "power"
    FLUX = "flux"
    COEFFICIENT = "coefficient"


# ---------------------------------------------------------------------------
# TransportProperties
# ---------------------------------------------------------------------------
class RadiationModelType(StrEnum):
    """Radiation model for single-region Boussinesq heat.

    ``none`` disables radiation; ``P1`` solves the incident-radiation
    equation.
    """

    NONE = "none"
    P1 = "P1"


class StrainFunctionType(StrEnum):
    """How ``strainRateFunction`` maps strain rate to viscosity.

    ``constant`` ignores the rate; ``polynomial`` evaluates
    ``sum(c * rate**e)``.
    """

    CONSTANT = "constant"
    POLYNOMIAL = "polynomial"


class TransportModelType(StrEnum):
    """Incompressible molecular viscosity model.

    Newtonian and generalized-Newtonian closures, plus Arrhenius
    variants that multiply the named base model by
    ``exp(-alpha*(T - Talpha))``.
    """

    NEWTONIAN = "Newtonian"
    BIRD_CARREAU = "BirdCarreau"
    CROSS_POWER_LAW = "CrossPowerLaw"
    POWER_LAW = "powerLaw"
    HERSCHEL_BULKLEY = "HerschelBulkley"
    CASSON = "Casson"
    STRAIN_RATE_FUNCTION = "strainRateFunction"
    ARRHENIUS_NEWTONIAN = "ArrheniusNewtonian"
    ARRHENIUS_BIRD_CARREAU = "ArrheniusBirdCarreau"
    ARRHENIUS_CASSON = "ArrheniusCasson"
    ARRHENIUS_CROSS_POWER_LAW = "ArrheniusCrossPowerLaw"
    ARRHENIUS_HERSCHEL_BULKLEY = "ArrheniusHerschelBulkley"


# ---------------------------------------------------------------------------
# TurbulenceProperties
# ---------------------------------------------------------------------------
class TurbulenceType(StrEnum):
    """Turbulence modelling level for the flow.

    ``laminar`` keeps ``nut = 0`` (aside from generalized-Newtonian
    molecular viscosity); ``RAS`` transports RANS variables; ``LES``
    uses an algebraic subgrid viscosity.
    """

    LAMINAR = "laminar"
    RAS = "RAS"
    LES = "LES"


class LaminarModelType(StrEnum):
    """Incompressible ``laminar`` ``model`` name. ``nut`` is zero."""

    STOKES = "Stokes"
    GENERALIZED_NEWTONIAN = "generalizedNewtonian"


class RASModelType(StrEnum):
    """Incompressible ``RAS`` ``model`` name.

    Members that share a ``nut`` closure are adjacent.
    """

    K_EPSILON = "kEpsilon"
    REALIZABLE_KE = "realizableKE"
    K_OMEGA_SST = "kOmegaSST"
    SPALART_ALLMARAS = "SpalartAllmaras"


class LESModelType(StrEnum):
    """Incompressible algebraic ``LES`` ``model`` name."""

    SMAGORINSKY = "Smagorinsky"
    WALE = "WALE"
    SIGMA = "sigma"


# ---------------------------------------------------------------------------
# ForceCoeffs
# ---------------------------------------------------------------------------
class ForceCoordMode(StrEnum):
    """Axes used by the force-coefficient function object."""

    DRAG_LIFT = auto()
    DRAG_PITCH = auto()


# ---------------------------------------------------------------------------
# Region statistics
# ---------------------------------------------------------------------------
class RegionType(StrEnum):
    """Shape of a region-statistics selection."""

    BOX = "box"


class RegionOperation(StrEnum):
    """Reduction of a cell field over a region."""

    MEAN = "mean"
    MIN = "min"
    MAX = "max"
    INTEGRAL = "integral"


# ---------------------------------------------------------------------------
# Equations
# ---------------------------------------------------------------------------


class EquationName(StrEnum):
    """User equation assembled beside the pressure-velocity step."""

    MOMENTUM = "momentum"
    TEMPERATURE = "temperature"
    RADIATION = "radiation"
    TURBULENT_KINETIC_ENERGY = "turbulent_kinetic_energy"
    DISSIPATION_RATE = "dissipation_rate"
    SPECIFIC_DISSIPATION_RATE = "specific_dissipation_rate"
    MODIFIED_VISCOSITY = "modified_viscosity"


# ---------------------------------------------------------------------------
# User-defined equations
# ---------------------------------------------------------------------------
class DiffusivityType(StrEnum):
    """Scalar-transport diffusivity selection."""

    CONSTANT = "constant"
    FIELD = "field"


class EquationType(StrEnum):
    """User equation assembled beside the pressure-velocity step."""

    SCALAR_TRANSPORT = "scalarTransport"


class EquationStage(StrEnum):
    """When a user equation runs inside one solver step.

    The names follow the pressure–velocity step.  An ``equations``
    application has no coupling and runs the stages in this order.
    """

    BEFORE_MOMENTUM = "beforeMomentum"
    AFTER_PRESSURE = "afterPressure"
    AFTER_TURBULENCE = "afterTurbulence"
