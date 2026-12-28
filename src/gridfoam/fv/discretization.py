"""Bind ``fvSchemes`` to ``fvm`` and ``fvc`` operators.

An ``FvDiscretization`` reads one ``FvSchemesConfig``.
``fvm`` and ``fvc`` look up the scheme from the field names, then call the
operator implementations.  The key is ``op(name)`` or ``op(a, b)``, with a
comma followed by a space, the same form as the normalized ``fvSchemes``
keys.  A missing key uses ``default``.  ``none`` selects no scheme.
``linearUpwind`` and ``LUST`` read the following gradient entry from
``gradSchemes`` when it is a key such as ``grad(U)``.
"""

from __future__ import annotations

from typing import final, override

from jaxtyping import Float
from torch import Tensor

from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.fv.factory import FiniteVolumeOperatorFactory
from gridfoam.fv.interfaces import (
    IDiscretization,
    IExplicitOperators,
    IImplicitOperators,
    IOperatorFactory,
)
from gridfoam.fv.matrix import FvMatrix
from gridfoam.fv.operators.ddt import CrankNicolsonMemory
from gridfoam.fv.operators.laplacian import uniform_diffusivity
from gridfoam.meta.config.fvschemes import FvSchemesConfig, select_scheme
from gridfoam.meta.config.scheme_lines import (
    DdtSelection,
    DivSelection,
    GradSelection,
    LaplacianSelection,
    SnGradSelection,
)


@final
class FvDiscretization(IDiscretization):
    """Apply the schemes from one ``fvSchemes`` configuration.

    Use ``fvm`` to assemble a matrix for an unknown field and ``fvc``
    to evaluate an operator on known field values.

    Parameters
    ----------
    config : FvSchemesConfig
        Scheme selections by operator and field name.
    operators : IOperatorFactory, optional
        Factory for the selected schemes. Defaults to
        ``FiniteVolumeOperatorFactory``.
    """

    def __init__(
        self,
        config: FvSchemesConfig,
        *,
        operators: IOperatorFactory | None = None,
    ) -> None:
        self._config = config
        self._operators: IOperatorFactory = (
            FiniteVolumeOperatorFactory() if operators is None else operators
        )
        self._fvm = Fvm(self)
        self._fvc = Fvc(self)

    @property
    @override
    def operators(self) -> IOperatorFactory:
        return self._operators

    @property
    @override
    def fvm(self) -> Fvm:
        return self._fvm

    @property
    @override
    def fvc(self) -> Fvc:
        return self._fvc

    @override
    def ddt_scheme(self, name: str) -> DdtSelection:
        """``ddt(<name>)`` from ``ddtSchemes``.

        Parameters
        ----------
        name : str
            Field name inside the ``ddt`` key.

        Returns
        -------
        DdtSelection
            The ``ddt(<name>)`` entry, or ``default`` when that key is
            absent.

        Raises
        ------
        ValueError
            If neither the key nor ``default`` is usable, including an
            explicit ``none``.
        """
        key = _key("ddt", name)
        return select_scheme(self._config.parsed_ddt, key, "ddtSchemes")

    @override
    def grad_scheme(self, key: str) -> GradSelection:
        """One ``gradSchemes`` entry.

        ``key`` is either ``grad(<name>)`` or the token written after
        ``linearUpwind`` and ``LUST``, such as ``grad(U)``.

        Parameters
        ----------
        key : str
            Complete ``gradSchemes`` key.

        Returns
        -------
        GradSelection
            The matching entry, or ``default`` when ``key`` is absent.

        Raises
        ------
        ValueError
            If neither ``key`` nor ``default`` is usable, including an
            explicit ``none``.
        """
        return select_scheme(self._config.parsed_grad, key, "gradSchemes")

    @override
    def div_scheme(self, *names: str) -> DivSelection:
        """``div(<names>)`` from ``divSchemes``.

        Parameters
        ----------
        *names : str
            Field names joined as ``div(<names>)``.

        Returns
        -------
        DivSelection
            The matching entry, or ``default`` when that key is absent.

        Raises
        ------
        ValueError
            If neither the key nor ``default`` is usable, including an
            explicit ``none``.
        """
        key = _key("div", *names)
        return select_scheme(self._config.parsed_div, key, "divSchemes")

    @override
    def laplacian_scheme(self, *names: str) -> LaplacianSelection:
        """``laplacian(<names>)`` from ``laplacianSchemes``.

        Parameters
        ----------
        *names : str
            Field names joined as ``laplacian(<names>)``.

        Returns
        -------
        LaplacianSelection
            The matching entry, or ``default`` when that key is absent.

        Raises
        ------
        ValueError
            If neither the key nor ``default`` is usable, including an
            explicit ``none``.
        """
        key = _key("laplacian", *names)
        return select_scheme(
            self._config.parsed_laplacian, key, "laplacianSchemes"
        )

    @override
    def sn_grad_scheme(self, name: str) -> SnGradSelection:
        """``snGrad(<name>)`` from ``snGradSchemes``.

        Parameters
        ----------
        name : str
            Field name inside the ``snGrad`` key.

        Returns
        -------
        SnGradSelection
            The matching entry, or ``default`` when that key is absent.

        Raises
        ------
        ValueError
            If neither the key nor ``default`` is usable, including an
            explicit ``none``.
        """
        key = _key("snGrad", name)
        return select_scheme(self._config.parsed_sn_grad, key, "snGradSchemes")

    @override
    def interpolation_scheme(self, name: str) -> None:
        """Require ``interpolate(<name>)`` to be ``linear``.

        Parameters
        ----------
        name : str
            Field name inside the ``interpolate`` key.

        Raises
        ------
        ValueError
            If neither the key nor ``default`` is usable, including an
            explicit ``none``.
        """
        key = _key("interpolate", name)
        select_scheme(
            self._config.parsed_interpolation, key, "interpolationSchemes"
        )


@final
class Fvm(IImplicitOperators):
    """Implicit operators; each call returns an ``FvMatrix``."""

    _discretization: IDiscretization

    def __init__(self, discretization: IDiscretization) -> None:
        self._discretization = discretization

    @override
    def ddt(
        self,
        field: CellField,
        dt: float | None,
        *,
        r_delta_t: Float[Tensor, " C"] | CellField | None = None,
        memory: CrankNicolsonMemory | None = None,
    ) -> FvMatrix:
        """Assemble the transient term for ``ddt(<field.name>)``.

        ``dt=None`` yields a zero steady-state operator.

        Parameters
        ----------
        field : CellField
            Cell field whose name selects the time scheme.
        dt : float or None
            Step width, or ``None`` for a zero steady-state operator.
        r_delta_t : Tensor or CellField, optional
            Cell-wise inverse time steps forwarded to the operator.
        memory : CrankNicolsonMemory, optional
            Crank-Nicolson state forwarded to the operator.

        Returns
        -------
        FvMatrix
            Volume-integrated transient term.

        Raises
        ------
        ValueError
            If ``field`` has no name, or the time scheme is missing or
            ``none``.
        """
        if dt is None:
            return FvMatrix.zeros(field.grid, field.component_shape)
        selected = self._discretization.ddt_scheme(_require_name(field))
        return self._discretization.operators.ddt(selected).assemble(
            field,
            dt,
            r_delta_t=r_delta_t,
            memory=memory,
        )

    @override
    def laplacian(self, gamma: CellField | float, psi: CellField) -> FvMatrix:
        """Assemble the implicit diffusion term.

        A cell-field diffusivity uses ``laplacian(<gamma>, <psi>)``;
        a number uses ``laplacian(<psi>)``.

        Parameters
        ----------
        gamma : CellField or float
            Diffusivity used to build the ``laplacian`` scheme key.
        psi : CellField
            Unknown whose name completes that key.

        Returns
        -------
        FvMatrix
            Volume-integrated implicit diffusion term.

        Raises
        ------
        ValueError
            If a cell field used in the key has no name, or the scheme
            is missing or ``none``.
        """
        if isinstance(gamma, CellField):
            key = (_require_name(gamma), _require_name(psi))
        else:
            key = (_require_name(psi),)
        selected = self._discretization.laplacian_scheme(*key)
        return self._discretization.operators.laplacian(selected).assemble(
            uniform_diffusivity(gamma, psi.grid), psi
        )

    @override
    def div(self, phi: FaceField, psi: CellField) -> FvMatrix:
        """Assemble the implicit convection term for ``div(<phi>, <psi>)``.

        Parameters
        ----------
        phi : FaceField
            Scalar face flux, the first name in the scheme key.
        psi : CellField
            Convected cell field.

        Returns
        -------
        FvMatrix
            Volume-integrated implicit convection term.

        Raises
        ------
        ValueError
            If ``phi`` or ``psi`` has no name, or the convection scheme
            is missing or ``none``.
        """
        selected = self._discretization.div_scheme(
            _require_name(phi), _require_name(psi)
        )
        return self._discretization.operators.div(selected).assemble(phi, psi)


@final
class Fvc(IExplicitOperators):
    """Explicit operators evaluated from ``fvSchemes``."""

    _discretization: IDiscretization

    def __init__(self, discretization: IDiscretization) -> None:
        self._discretization = discretization

    @override
    def grad(self, field: CellField) -> Float[Tensor, " C *s 3"]:
        """Explicit cell gradient for ``grad(<field.name>)``.

        Parameters
        ----------
        field : CellField
            Cell field whose name selects the gradient scheme.

        Returns
        -------
        Tensor
            Cell gradient of shape ``(C, *s, 3)``.

        Raises
        ------
        ValueError
            If ``field`` has no name, or the gradient scheme is missing
            or ``none``.
        """
        selected = self._discretization.grad_scheme(
            _key("grad", _require_name(field))
        )
        return self._discretization.operators.grad(selected).evaluate(field)

    @override
    def div(
        self, phi: CellField | FaceField, psi: CellField | None = None
    ) -> Float[Tensor, " C *s"]:
        """Explicit divergence of a cell field or convective flux form.

        Without ``psi``, ``phi`` is the diverged cell field; with ``psi``,
        ``phi`` is the face flux and the key is ``div(<phi>, <psi>)``.

        Parameters
        ----------
        phi : CellField or FaceField
            Diverged cell field when ``psi`` is omitted, otherwise the
            face flux.
        psi : CellField, optional
            Convected cell field.

        Returns
        -------
        Tensor
            Explicit cell divergence of shape ``(C, *s)``.

        Raises
        ------
        TypeError
            If ``psi`` is omitted and ``phi`` is not a cell field, or
            ``psi`` is given and ``phi`` is not a face field.
        ValueError
            If a field used in the scheme key has no name, or the scheme
            is missing or ``none``.
        """
        if psi is None:
            if not isinstance(phi, CellField):
                raise TypeError("fvc.div(psi) takes a cell field")
            selected = self._discretization.div_scheme(_require_name(phi))
            return self._discretization.operators.div(selected).evaluate(phi)
        if not isinstance(phi, FaceField):
            raise TypeError("fvc.div(phi, psi) takes a face flux")
        selected = self._discretization.div_scheme(
            _require_name(phi), _require_name(psi)
        )
        return self._discretization.operators.div(selected).evaluate(psi, phi)

    @override
    def sn_grad(self, field: CellField) -> FaceField:
        """Surface-normal gradient for ``snGrad(<field.name>)``.

        Parameters
        ----------
        field : CellField
            Cell field whose name selects the surface-normal scheme.

        Returns
        -------
        FaceField
            Surface-normal gradient on faces.

        Raises
        ------
        ValueError
            If ``field`` has no name, or the scheme is missing or
            ``none``.
        """
        selected = self._discretization.sn_grad_scheme(_require_name(field))
        return self._discretization.operators.sn_grad(selected).evaluate(field)

    @override
    def interpolate(self, field: CellField) -> FaceField:
        """Linear face interpolation of a cell field.

        Parameters
        ----------
        field : CellField
            Cell field whose name selects ``interpolate(<field.name>)``.

        Returns
        -------
        FaceField
            Linear interpolation of ``field`` onto faces.

        Raises
        ------
        ValueError
            If ``field`` has no name, or the interpolation scheme is
            missing or ``none``.
        """
        self._discretization.interpolation_scheme(_require_name(field))
        return self._discretization.operators.interpolation().evaluate(field)


def _key(operator: str, *names: str) -> str:
    return f"{operator}({', '.join(names)})"


def _require_name(field: CellField | FaceField) -> str:
    if not field.name:
        raise ValueError("fvSchemes lookup needs a field name")
    return field.name
