.. _contributor-testing:

Testing
========

Choose the smallest test that can show whether the behavior is correct.
Use unit tests for isolated logic, integration tests for cooperating
components, and end-to-end tests for complete user workflows.

Run the checks
--------------

Run a focused test while developing:

.. code-block:: console

   $ uv run pytest tests/unit/meta/test_config_yaml.py

Run the default suite with coverage, or the static checks used by CI:

.. code-block:: console

   $ make cpu-test
   $ make lint

The default suite excludes ``slow``, ``profile``, and ``benchmark`` tests.
``make cpu-test`` reports missing coverage lines and the five slowest tests.
The CPU CI job installs the ``test`` dependency group with the ``cpu`` extra
before running this target.

Choose where the test belongs
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Location
     - Use it for
   * - ``tests/unit/``
     - Parsers, configuration models, factories, and numerical helpers that
       can be checked without building a real mesh.
   * - ``tests/integration/``
     - Mesh-based operators, field and solver interactions, and configuration
       that connects several components.
   * - ``tests/e2e/``
     - Complete simulations and their user-visible outputs.
   * - ``tests/profile/``
     - Runtime and memory measurements, separate from correctness checks.

Keep unit tests small and failures easy to locate. Integration tests should
exercise the connection between components with a small representative mesh.
Share fixtures where this saves setup cost without coupling tests through
mutable state. Reserve full example runs for behavior that needs the complete
workflow.

Make the behavior clear
-----------------------

Name each test for the condition and expected result. A module docstring
summarizes what the file covers; a short test docstring explains a boundary
case or numerical assumption when needed. Keep setup, action, and assertions
easy to follow, and annotate test functions with ``-> None``.

Use ``pytest.mark.parametrize`` for independent examples of the same rule.
Keep sequential operations in one test when their order matters, such as
history advancement or replay. Small helpers should expose the inputs relevant
to the test instead of hiding them.

Avoid duplicating a shared rule across every caller, but retain checks for
each caller's own responsibilities. For example, test scheme lookup precedence
once, then check that each operator actually uses its selected scheme.

When consolidating tests, preserve boundary cases, independent numerical
references, and gradient checks. To test copying, mutate the tensor from
which the snapshot was saved and verify that the snapshot stays unchanged.
Mutating an unrelated tensor does not establish storage isolation.

Check numerical results and gradients
-------------------------------------

Use an analytical result or an independent implementation when possible.
Explain tolerance choices and convergence thresholds. Check tensor shape,
dtype, and device when they are part of the contract.

If a change affects a differentiable path, check both the primal result and
its gradient. Small deterministic problems in double precision are suitable
for finite differences or comparison with a dense PyTorch reference. Solver
changes must preserve the default implicit adjoint; test
``grad_mode="unrolled"`` separately when supported.

Measure performance separately
------------------------------

``make benchmark``, ``make profile-time``, and ``make profile-memory`` run CPU
and CUDA sequentially with separate results. Set ``PERF_DEVICES=cpu`` or
``PERF_DEVICES=cuda`` to select one device. For a short profiling run:

.. code-block:: console

   $ make profile-time PERF_DEVICES=cpu PERF_ARGS="--steps 2 --resolution '5 2 2'"

Time reports go to ``tests/profile/outputs/time/{cpu,cuda}/`` and memory
reports to ``tests/profile/outputs/memory/{cpu,cuda}/``. Memory reports include
host allocations and, for CUDA, PyTorch allocator counters and snapshots.
See ``tests/profile/README.md`` for workload options and how to interpret the
measurements. Mark expensive pytest cases with ``benchmark``, ``profile``,
or ``slow`` as appropriate.
