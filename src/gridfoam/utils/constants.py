"""Numerical floors and the Stefan–Boltzmann constant.

The float limits follow OpenFOAM 2412 ``scalar.H``.
``STEFAN_BOLTZMANN`` is ``physicoChemical::sigma``.
"""

#: OpenFOAM ``VSMALL`` for 32-bit scalars.
FLOAT32_VSMALL: float = 1e-37
#: OpenFOAM ``VSMALL`` for 64-bit scalars.
FLOAT64_VSMALL: float = 1e-300
#: Large 32-bit stand-in from OpenFOAM ``scalar.H``.
FLOAT32_BIG: float = 1e6
#: Large 64-bit stand-in from OpenFOAM ``scalar.H``.
FLOAT64_BIG: float = 1e15
#: Stefan–Boltzmann constant, in W/m^2/K^4.
STEFAN_BOLTZMANN: float = 5.670367e-8
