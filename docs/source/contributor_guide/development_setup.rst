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

Runtime type checking is enabled by default. Leave it enabled for development
and correctness tests so that shape and type errors are reported where they
occur. Benchmarks and profiling runs can disable it to measure performance:

.. code-block:: console

   $ GRIDFOAM_RUNTIME_TYPE_CHECKS=0 uv run python path/to/script.py
