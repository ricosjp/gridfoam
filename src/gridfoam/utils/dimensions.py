"""Physical dimensions and compatibility checks for fields and operators."""

from collections.abc import Mapping, Sequence

from phlower_tensor import (
    PhlowerDimensionTensor,
    phlower_dimension_tensor,
    zero_dimension_tensor,
)

# OpenFOAM dimensionSet::dimensionType, in bracket order.
_BASES: tuple[str, ...] = ("M", "L", "T", "Theta", "N", "I", "J")


class DimensionMismatchError(ValueError):
    """Dimensions differ where OpenFOAM requires a single dimensionSet."""


def _from_symbol_sequence(
    values: Sequence[float],
) -> PhlowerDimensionTensor:
    if len(values) != len(_BASES):
        raise ValueError(
            "dimensionSet has 7 exponents "
            + "[mass length time temperature moles current luminousIntensity]"
        )
    symbol_to_exponent = {
        symbol: float(values[index]) for index, symbol in enumerate(_BASES)
    }
    return phlower_dimension_tensor(symbol_to_exponent)


def _from_symbol_map(
    values: Mapping[str, float | int],
) -> PhlowerDimensionTensor:
    dictionary = {symbol: float(value) for symbol, value in values.items()}
    return phlower_dimension_tensor(dictionary)


def _parse_brackets(text: str) -> PhlowerDimensionTensor:
    body = text.strip()
    if len(body) < 2 or body[0] != "[" or body[-1] != "]":
        raise ValueError(
            "dimensionSet must look like [0 1 -1 0 0 0 0] "
            + "(mass length time temperature moles current luminousIntensity)"
        )
    values = [float(part) for part in body[1:-1].split()]
    return _from_symbol_sequence(values)


def to_dimensions(value: object) -> PhlowerDimensionTensor:
    """Parse an OpenFOAM ``dimensionSet``.

    Accepts a ``PhlowerDimensionTensor``, bracket string, seven exponents,
    or a map keyed by ``M L T Theta N I J``. ``None`` is not accepted.

    Parameters
    ----------
    value : object
        ``PhlowerDimensionTensor``, bracket string, seven exponents, or
        a symbol map.

    Returns
    -------
    PhlowerDimensionTensor
        Parsed ``dimensionSet``.

    Raises
    ------
    TypeError, ValueError
        Unrecognised input or invalid exponents.
    """
    if isinstance(value, PhlowerDimensionTensor):
        return value
    if isinstance(value, str):
        return _parse_brackets(value)
    if isinstance(value, Mapping):
        return _from_symbol_map(value)
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        return _from_symbol_sequence(value)
    raise TypeError(
        "dimensionSet must be a bracket, seven exponents, " + "a symbol map"
    )


def assert_compatible(
    left: PhlowerDimensionTensor,
    right: PhlowerDimensionTensor,
    context: str = "",
) -> None:
    """Require matching OpenFOAM ``dimensionSet`` exponents.

    Parameters
    ----------
    left : PhlowerDimensionTensor
        Exponents expected to match ``right``.
    right : PhlowerDimensionTensor
        Exponents expected to match ``left``.
    context : str, optional
        Prefix of the mismatch message.

    Raises
    ------
    DimensionMismatchError
        Exponents differ; optional ``context`` prefixes the message.
    """
    if left == right:
        return
    where = f"{context}: " if context else ""
    raise DimensionMismatchError(
        f"{where}{left.to_dict()} and {right.to_dict()}"
    )


# OpenCFD dimensionSets.C. Arguments are mass, length, time, temperature,
# moles, current, luminousIntensity.
dimless = zero_dimension_tensor(None)
dimMass = phlower_dimension_tensor({"M": 1.0})
dimLength = phlower_dimension_tensor({"L": 1.0})
dimTime = phlower_dimension_tensor({"T": 1.0})
dimTemperature = phlower_dimension_tensor({"Theta": 1.0})
dimMoles = phlower_dimension_tensor({"N": 1.0})
dimCurrent = phlower_dimension_tensor({"I": 1.0})
dimLuminousIntensity = phlower_dimension_tensor({"J": 1.0})

dimArea = dimLength * dimLength
dimVolume = dimArea * dimLength
dimVelocity = dimLength / dimTime
dimAcceleration = dimVelocity / dimTime
dimDensity = dimMass / dimVolume
dimForce = dimMass * dimAcceleration
dimEnergy = dimForce * dimLength
dimPower = dimEnergy / dimTime
dimPressure = dimForce / dimArea
dimCompressibility = dimDensity / dimPressure
dimGasConstant = dimEnergy / (dimMass * dimTemperature)
dimSpecificHeatCapacity = dimGasConstant
dimViscosity = dimArea / dimTime
dimDynamicViscosity = dimDensity * dimViscosity
# Thermal diffusivity ``alphaEff`` shares ``[L^2/T]`` with ``nu``.
dimThermalDiffusivity = dimViscosity
# Specific energy / kinematic head: ``k``, ``gh``, ``|U|^2/2``.
dimSpecificEnergy = dimEnergy / dimMass
dimTurbulentKineticEnergy = dimSpecificEnergy
dimTurbulentDissipationRate = dimSpecificEnergy / dimTime
dimSpecificDissipationRate = dimless / dimTime
dimSqrtTime = phlower_dimension_tensor({"T": 0.5})
# P1 radiation: ``G`` and ``qr`` are power per area; ``a`` and
# ``sigmaEff`` are inverse length; ``sigma`` is Stefan–Boltzmann;
# ``gammaRad = 1/(3a+sigmaEff)`` is length.
dimEnergyFlux = dimPower / dimArea
dimAbsorptionCoefficient = dimless / dimLength
dimStefanBoltzmann = dimEnergyFlux / (dimTemperature**4)
dimRadiationDiffusivity = dimLength

# Incompressible p is dimPressure/dimDensity.
# phi is the volumetric flux fvc::flux(U).
# Compressible p is dimPressure (rhoPimpleFoam).
# Compressible phi is linearInterpolate(rho*U) & Sf.
# Phi is dimLength*dimVelocity in potentialFoam for either formulation.
# rAU is 1/A_U: time when A_U is 1/time, and time/density when the
# momentum equation is fvm::ddt(rho, U).
dimKinematicPressure = dimPressure / dimDensity
dimVolumetricFlux = dimVolume / dimTime
dimMassFlux = dimDensity * dimVelocity * dimArea
dimVelocityPotential = dimLength * dimVelocity
dimCompressibleRau = dimTime / dimDensity
