.. _contributor-development-setup:

Development setup
=================

Use Python 3.12 and `uv <https://docs.astral.sh/uv/>`_ to manage the development
environment. Run the commands below from the repository root.

Install dependencies
--------------------

For a CPU environment:

.. code-block:: console

   $ uv sync --extra cpu --group dev

The ``dev`` group includes testing, linting, and documentation tools. Fluxel
and graphlow are regular project dependencies and are installed by ``uv``.

For CUDA, replace ``cpu`` with ``cu118`` or ``cu124``, according to your
environment. Select only one PyTorch extra. The equivalent Make target is:

.. code-block:: console

   $ make dev-install CUDA_TAG=cpu

Without ``CUDA_TAG``, ``make dev-install`` selects ``cu124``.

Run checks
----------

Choose checks that cover the change you are making:

.. code-block:: console

   $ make lint
   $ make cpu-test
   $ make document

``make lint`` runs Pyrefly and Ruff, including a formatting check.
``make cpu-test`` runs the default test suite with coverage; it excludes
tests marked ``slow``, ``profile``, or ``benchmark``. See :doc:`testing` for
focused test commands and guidance on where new tests belong.

Build documentation
-------------------

``make document`` rebuilds the HTML in ``docs/build/`` and treats Sphinx
warnings as errors. Open ``docs/build/index.html`` to check the rendered
pages. The target removes the previous HTML and generated API pages before
building; handwritten sources are retained. See :doc:`documentation` for
writing conventions.

Runtime type checks
-------------------

``make cpu-test`` sets ``GRIDFOAM_RUNTIME_TYPE_CHECKS=1``. The test
``conftest.py`` then installs jaxtyping's import hook with beartype before
any ``gridfoam`` module is imported, so every annotated call checks its
argument types and array shapes. A shape annotation such as
``Float[Tensor, " C 3"]`` is therefore a contract, not a comment.

The checks make iteration-heavy tests several times slower, so a plain
``uv run pytest`` and scripts run without them. Turn them on for a focused
run when a change touches annotated signatures:

.. code-block:: console

   $ GRIDFOAM_RUNTIME_TYPE_CHECKS=1 uv run pytest tests/unit/fv

Each annotation must hold for every valid call:

* Reuse an axis name only for axes that must have equal size. Elements of
  a variable-length collection use the anonymous axis ``_``, as in
  ``tuple[Int[Tensor, " _"], ...]``.
* Do not share axis names across the members of a union; the first member
  binds them. Annotate the parameter as ``Float[Tensor, "..."]`` and
  describe the accepted shapes in the docstring instead.
* Use ``def create[G: IGrid](cls: type[G], ...) -> G`` instead of
  ``typing.Self``, which beartype cannot check on a single method.
* A ``typing.Protocol`` used in a signature needs ``@runtime_checkable``.
  A library protocol without it, such as pydantic's
  ``SerializerFunctionWrapHandler``, is annotated as the matching
  ``Callable`` instead.

A test that passes ill-typed values on purpose, to reach a runtime guard,
is marked ``@pytest.mark.untyped_input``; the checks are off for that
test.
