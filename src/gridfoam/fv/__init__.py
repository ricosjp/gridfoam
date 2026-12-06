"""Physics-agnostic finite-volume operators (OpenFOAM ``fvm`` / ``fvc``).

Every operator acts on a named ``CellField`` or
``FaceField`` of any rank and returns either an
``FvMatrix`` or explicit values.  Nothing here
knows which equation is being solved; constitutive terms such as the
viscous stress live in ``gridfoam.physics``.

Notes
-----
Package contents:

``discretization``
    ``FvDiscretization`` binds ``fvSchemes`` to ``fvm`` / ``fvc`` facades.
``matrix``
    ``FvMatrix`` and the boundary-side diagonals used in assembly.
``operators``
    Discrete operators: ``ddt``, ``laplacian``, ``div``, ``grad``,
    ``sn_grad``, ``flux``, ``reconstruct``.
``interpolate``
    Cell-to-face interpolation, convection surface schemes, and
    two-point ``weights``.

Importing from this package gives the operator surface. Time schemes are
selected in ``TimeDerivative``, which ``ddt`` and ``ddt_corr`` call; spatial
schemes are implemented in their respective operator and interpolation
modules.
"""

from gridfoam.fv.discretization import Fvc, FvDiscretization, Fvm
from gridfoam.fv.factory import FiniteVolumeOperatorFactory
from gridfoam.fv.interfaces import (
    IDdtOperator,
    IDiscretization,
    IDivOperator,
    IGradOperator,
    IInterpolationOperator,
    ILaplacianOperator,
    IOperatorFactory,
    ISnGradOperator,
)
from gridfoam.fv.interpolate import (
    face_correction,
    interpolate,
    owner_weight,
    surface_interpolate,
)
from gridfoam.fv.matrix import FvMatrix, InternalCoeffs
from gridfoam.fv.operators.ddt import (
    CrankNicolsonMemory,
    DdtCorrMemory,
    ddt,
    ddt_corr,
    old_time_levels,
)
from gridfoam.fv.operators.div import div, gauss_div, implicit_div
from gridfoam.fv.operators.flux import flux
from gridfoam.fv.operators.grad import gauss_gradient, grad
from gridfoam.fv.operators.laplacian import (
    boundary_flux,
    fvc_laplacian,
    laplacian,
)
from gridfoam.fv.operators.reconstruct import reconstruct
from gridfoam.fv.operators.sn_grad import sn_grad

__all__ = [
    "IDiscretization",
    "IOperatorFactory",
    "FiniteVolumeOperatorFactory",
    "IGradOperator",
    "ISnGradOperator",
    "IInterpolationOperator",
    "IDivOperator",
    "ILaplacianOperator",
    "IDdtOperator",
    "CrankNicolsonMemory",
    "DdtCorrMemory",
    "Fvc",
    "Fvm",
    "FvMatrix",
    "InternalCoeffs",
    "FvDiscretization",
    "boundary_flux",
    "ddt",
    "ddt_corr",
    "div",
    "face_correction",
    "flux",
    "fvc_laplacian",
    "gauss_div",
    "gauss_gradient",
    "grad",
    "implicit_div",
    "interpolate",
    "laplacian",
    "old_time_levels",
    "owner_weight",
    "reconstruct",
    "sn_grad",
    "surface_interpolate",
]
