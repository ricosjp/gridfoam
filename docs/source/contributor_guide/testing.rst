.. _contributor-testing:

Testing
========

Choose the smallest test that can show whether the behavior is correct.
Use unit tests for one module and integration tests when several packages
must run together.

Run the checks
--------------

Run a focused test while developing:

.. code-block:: console

   $ uv run pytest tests/unit/meta/config/test_case.py

Run the default suite with coverage, or the static checks used by CI:

.. code-block:: console

   $ make test-cpu
   $ make lint

The CPU CI job installs the ``test`` dependency group with the ``cpu`` extra
and runs ``make test-cpu``. This command checks types at runtime, reports
uncovered lines and fails below 90 percent coverage. The default suite
excludes ``slow``, ``profile``, ``benchmark`` and ``gpu`` tests.

* ``make test-gpu`` compares CUDA and CPU results. It skips these tests
  locally when CUDA is unavailable. Benchmarks and profiles run separately.
* ``make test-slow`` runs the tests marked ``slow``.
* ``make test-coverage`` measures branch coverage for the default suite and
  writes HTML and JSON reports to ``htmlcov/``.

Coverage in GitLab CI
---------------------

The ``gpu-test`` job runs ``make test-gpu`` on a runner tagged ``gpu``
with the ``cu124`` extra. The job checks that PyTorch can access a CUDA
device before starting pytest. A missing device fails the job.

The ``coverage`` job waits for both ``cpu-test`` and ``gpu-test``. It merges
``.coverage.cpu`` and ``.coverage.gpu`` so each executed line counts once.
GitLab shows the combined line coverage. Open ``coverage/index.html`` in
the job artifacts for the full report. The same data supplies the Cobertura
report for merge request diffs.

Choose where the test belongs
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Location
     - Use it for
   * - ``tests/unit/<package>/test_<module>.py``
     - One source module, called directly. A synthetic grid fixture is fine.
       The path mirrors ``src/gridfoam``.
   * - ``tests/integration/<package>/test_<module>.py``
     - Behavior that appears only when several packages run together, such
       as ``Runner`` or a coupling step. One source module has one test file,
       in ``unit`` or ``integration``.
   * - ``tests/profile/``
     - Runtime and memory measurements, separate from correctness checks.

Keep unit tests small and failures easy to locate. In a file that checks both
rejected inputs and numerical values, put them in ``TestErrorHandling`` and
``TestNumerics``. Compare numerical results with an analytical reference on
CPU. Mark the CUDA agreement test with ``gpu`` and use
``tests.helpers.devices.assert_matches_cuda``; for a case built from a
configuration, pass a function of the device to ``assert_case_matches_cuda``.
Build the slip channel with ``tests.helpers.cases.build_flow_case(tmp_path)``
and share the parametrized ``cartesian_grid`` fixture.

Share builders as plain functions in ``tests/helpers`` and import them. Keep
fixtures for setup that needs pytest, such as ``tmp_path``; a fixture that
only returns a function hides where the code lives. Do not import from a
``conftest.py``.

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
changes must preserve the default implicit adjoint. Test
``grad_mode=SolverGradMode.UNROLLED`` separately when supported.

Measure performance separately
------------------------------

Run performance measurements locally. See :doc:`../performance/index`
for recorded runs and :doc:`../performance/methodology` to export a
summary for the shared documentation.

``make perf-all`` runs ``perf-benchmark``, ``perf-time`` and ``perf-memory``.
Each command measures CPU and CUDA sequentially and saves separate results.
Set ``PERF_DEVICES=cpu`` or ``PERF_DEVICES=cuda`` to select one device.
This example profiles two steps on a small CPU mesh.

.. code-block:: console

   $ make perf-time PERF_DEVICES=cpu PERF_ARGS="--steps 2 --resolution '5 2 2'"

Time reports go to ``tests/profile/outputs/time/{cpu,cuda}/`` and memory
reports to ``tests/profile/outputs/memory/{cpu,cuda}/``. Memory reports include
host allocations and, for CUDA, PyTorch allocator counters and snapshots.
See ``tests/profile/README.md`` for workload options and how to interpret the
measurements. Mark expensive pytest cases with ``benchmark``, ``profile``,
``gpu``, or ``slow`` as appropriate. A test that places tensors on CUDA
uses ``gpu``.

.. _mechanical-checks:

What the checks enforce
-----------------------

Use these checks to verify the :doc:`architecture/guidelines`.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Check
     - Rule
   * - ``lint-imports`` (``make lint``)
     - Package layers, sibling independence and the shared runner step.
   * - ruff ``INP001`` (``make lint``)
     - Every directory under ``src`` has an ``__init__.py``. import-linter
       does not analyze namespace subpackages, so a missing file would hide
       their imports from the layer check.
   * - pyrefly (``make lint``)
     - Types in ``src``, ``tests``, ``examples``, ``experiments``,
       ``validations`` and ``verifications``, including exhaustive
       ``match`` statements that end in ``assert_never``.
   * - Runtime type checks (``make test-cpu``)
     - Argument types and array shapes of every annotated call in the
       test suite. See :doc:`development_setup`.
   * - ``tests/unit/test_architecture.py``
     - Classes inherit only interfaces. Modules import names from their
       owning module, not from a package ``__init__``.
   * - ``tests/unit/test_case_configs.py``
     - Every YAML case file outside ``src`` validates against the current
       configuration schema.
   * - ``tests/unit/test_code_tours.py``
     - English and Japanese CodeTours visit the same files and directories
       and show the same commands. Each pattern matches once, each sequence
       stays in its language and Python commands match the guides.

During review, check the use of private modules and the placement of
interfaces, shared data, enums and input validation. Check composition
outside ``src`` as well.
