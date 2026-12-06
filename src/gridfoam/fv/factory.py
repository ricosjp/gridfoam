"""Construction of the built-in finite-volume operators."""

from typing import final, override

from gridfoam.fv.interfaces import (
    IDdtOperator,
    IDivOperator,
    IGradOperator,
    IInterpolationOperator,
    ILaplacianOperator,
    IOperatorFactory,
    ISnGradOperator,
)
from gridfoam.fv.interpolate.interpolate import LinearInterpolation
from gridfoam.fv.operators.ddt import TimeDerivative
from gridfoam.fv.operators.div import BoundedDiv, GaussDiv
from gridfoam.fv.operators.grad import make_gradient
from gridfoam.fv.operators.laplacian import GaussLaplacian
from gridfoam.fv.operators.sn_grad import SnGrad
from gridfoam.meta.config.scheme_lines import (
    DdtSelection,
    DivSelection,
    GradSelection,
    LaplacianSelection,
    SnGradSelection,
)


@final
class FiniteVolumeOperatorFactory(IOperatorFactory):
    """Default implementation of IOperatorFactory.

    To replace one family of operators, wrap an instance in another
    :class:`IOperatorFactory` that delegates the other methods; the
    equations and algorithms continue to use the same interfaces.
    """

    @override
    def grad(self, selection: GradSelection) -> IGradOperator:
        return make_gradient(
            selection.scheme, coeff=selection.coeff, base=selection.base
        )

    @override
    def div(self, selection: DivSelection) -> IDivOperator:
        gauss = GaussDiv(
            selection.scheme,
            coeff=selection.coeff,
            grad_scheme=selection.grad_scheme,
            grad_coeff=selection.grad_coeff,
            grad_base=selection.grad_base,
        )
        return BoundedDiv(gauss) if selection.bounded else gauss

    @override
    def laplacian(self, selection: LaplacianSelection) -> ILaplacianOperator:
        return GaussLaplacian(selection.scheme, coeff=selection.coeff)

    @override
    def ddt(self, selection: DdtSelection) -> IDdtOperator:
        return TimeDerivative(selection.scheme, oc_coeff=selection.oc_coeff)

    @override
    def sn_grad(self, selection: SnGradSelection) -> ISnGradOperator:
        return SnGrad(selection.scheme, coeff=selection.coeff)

    @override
    def interpolation(self) -> IInterpolationOperator:
        return LinearInterpolation()
