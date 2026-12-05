"""Incompressible momentum: ddt(U) + div(phi,U) - div(stress)."""

from __future__ import annotations

from torch import Tensor

from gridfoam.boundary.correct import correct_inlet_outlet
from gridfoam.core.fields import CellField, FaceField
from gridfoam.equation.interfaces import IEquation
from gridfoam.fv.interfaces import IDiscretization
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.meta.enums import EquationName
from gridfoam.meta.field_names import NU_EFF, VELOCITY
from gridfoam.meta.term_names import (
    TermName,
    ddt_name,
    div_name,
    laplacian_name,
    stress_divergence_name,
)
from gridfoam.physics.flow.stress import viscous_stress_divergence
from gridfoam.utils.dimensions import (
    assert_compatible,
    dimVelocity,
    dimViscosity,
    dimVolumetricFlux,
)


class MomentumEquation(IEquation):
    """ddt(U) + div(phi,U) - laplacian(nuEff,U) - div(stress)."""

    def __init__(
        self,
        scheme: IDiscretization,
        phi: FaceField,
        nu_eff: CellField,
    ) -> None:
        self.scheme = scheme
        self.phi = phi
        self.nu_eff = nu_eff

    @property
    def name(self) -> EquationName:
        """Equation identity used to select momentum operator weights."""
        return EquationName.MOMENTUM

    def correct(self, field: CellField) -> CellField:
        return correct_inlet_outlet(field, self.phi)

    def assemble(
        self,
        field: CellField,
        *,
        dt: float | None = None,
        r_delta_t: Tensor | CellField | None = None,
        memory: CrankNicolsonMemory | None = None,
    ) -> dict[TermName, FvMatrix]:
        """Assemble the pressure-free momentum operator directly.

        ddt(U) + div(phi,U) - laplacian(nuEff,U)
        - div(nuEff*dev2(T(grad(U)))) = -grad(p) + buoyancy.

        The predictor adds the right-hand side after relaxing this matrix;
        pressure correction uses its A and H without pressure or buoyancy.
        ``MOMENTUM`` selects the operator weights; ``U`` remains the unknown
        and the name used in discretisation settings.

        Parameters
        ----------
        field : CellField
            Velocity unknown, which must be named ``U``.
        dt : float, optional
            Time-step width passed to ``ddt``, or ``None`` to omit it.
        r_delta_t : Tensor or CellField, optional
            Cell-wise inverse time steps for ``localEuler``.
        memory : CrankNicolsonMemory, optional
            Persistent derivative history for ``ddt``.

        Returns
        -------
        dict of TermName to FvMatrix
            Unweighted momentum terms with the signs written above.

        Raises
        ------
        ValueError
            The velocity field is not named ``U``.
        """
        velocity = field
        scheme, phi, nu_eff = self.scheme, self.phi, self.nu_eff
        if velocity.name != VELOCITY:
            raise ValueError("momentum requires the field name U")
        assert_compatible(velocity.dimension, dimVelocity, VELOCITY)
        assert_compatible(phi.dimension, dimVolumetricFlux, "momentum phi")
        assert_compatible(nu_eff.dimension, dimViscosity, NU_EFF)
        field = velocity
        fvm = scheme.fvm
        return {
            ddt_name(VELOCITY): fvm.ddt(
                field, dt, r_delta_t=r_delta_t, memory=memory
            ),
            div_name(VELOCITY): fvm.div(phi, field),
            laplacian_name(VELOCITY, NU_EFF): -fvm.laplacian(nu_eff, field),
            stress_divergence_name(VELOCITY): -viscous_stress_divergence(
                field, nu_eff, scheme
            ),
        }
