.. _contributor-development-setup:

Development setup
=================

Use Python 3.12 and `uv <https://docs.astral.sh/uv/>`_ to manage the development
environment. Run ``make help`` from the repository root to see all commands.
Related tasks share a prefix, such as ``test-`` for test suites and ``perf-``
for benchmarks and profiling.

Install dependencies
--------------------

For a CPU environment:

.. code-block:: console

   $ uv sync --extra cpu --group dev

The ``dev`` group includes testing, linting, and documentation tools. Fluxel
and graphlow are regular project dependencies and are installed by ``uv``.

For CUDA, replace ``cpu`` with ``cu118`` or ``cu124``, according to your
environment. Select only one PyTorch extra.

The Make target for development refreshes and reinstalls dependencies.
This example selects the CPU build.

.. code-block:: console

   $ make env-install-dev CUDA_TAG=cpu

Both ``make env-install`` and ``make env-install-dev`` default to ``cu124``.
Use ``make env-info`` to check the system and Python versions.

Run checks
----------

Choose checks that cover the change you are making:

.. code-block:: console

   $ make lint
   $ make test-cpu

``make lint`` runs Pyrefly, Ruff (including formatting) and import-linter.
``make test-cpu`` runs the default CPU suite with coverage and runtime
type checks. See :doc:`testing` for excluded markers, focused commands
and guidance on where new tests belong.

Build documentation
-------------------

``make docs`` rebuilds the HTML in ``docs/build/`` and treats Sphinx
warnings as errors. Open ``docs/build/index.html`` to check the rendered
pages. The target removes the previous HTML and generated API pages before
building; handwritten sources are retained. See :doc:`documentation` for
writing conventions.

Runtime type checks
-------------------

``make test-cpu`` sets ``GRIDFOAM_RUNTIME_TYPE_CHECKS=1``. The test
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
