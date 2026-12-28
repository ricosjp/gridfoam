.. _contributor-documentation:

Documentation
=============

Documentation sources live under ``docs/source`` and use reStructuredText.
Keep pages short near the top of the tree; put detail on deeper pages.

Detail by depth
---------------

Index pages
   One short paragraph and links to the next pages.

Overview pages
   Maps, responsibilities, and runtime flow without checklists or large
   excerpts.

Task and contract pages
   Steps, shapes, caveats, and testing checklists.

Python docstrings
   Public API behavior closest to the implementation.

Where content belongs
---------------------

``docs/source/user_guide``
   Installation, configuration, and running examples.

``docs/source/examples``
   Runnable simulation, optimization, and sensitivity workflows.

``docs/source/verifications``
   Checks against exact answers: analytical and manufactured solutions,
   orders of accuracy, conservation, and gradients. Concept diagrams are
   SVGs in ``_static/verifications/``; result plots are staged from
   ``verifications/<category>/<case>/plots/`` during the build.

``docs/source/validations``
   Comparisons with experiments, correlations, and published benchmarks.
   Concept diagrams are SVGs in ``_static/validations/``; result plots are
   staged from ``validations/<category>/<case>/plots/`` during the build.

``docs/source/api_reference``
   Public Python API generated from explicit autosummary lists.

``docs/source/contributor_guide``
   Architecture overviews, setup, extension checklists, and project policies.

``docs/source/release_notes``
   Version history and migration notes.

Writing conventions
-------------------

* Write documentation and Python docstrings in English.
* Start with what the reader can do, then explain the steps and their result.
* Introduce a term before using its abbreviation, and keep implementation
  details close to the task that needs them.
* Distinguish current behavior from planned behavior explicitly.
* Link to a design concept instead of copying it into several task pages.
* Keep diagram text to axes, symbols, legends, and short labels. Put
  explanations in captions or body text. For validation reference graphs,
  match the result plot's coordinates, scales, and case parameters; identify
  qualitative sketches in the caption.
* Prefer references to stable classes or modules over exhaustive file trees,
  which become stale quickly.

Python docstrings
-----------------

Use NumPy style. Start with the operation or decision the caller needs to
make. For example, the summary of ``CellField.with_data`` says which values
change and which boundary conditions the returned field keeps.

* Explain defaults, units, tensor shapes and any changes to the inputs.
  Use the symbols from the signature, such as ``[C, *s]`` for cell data
  and ``[Fp, *s]`` for values on one patch side. State what ``None`` means.
* Describe stored fields under ``Attributes`` and properties in their own
  docstrings. Link to a field with ``:attr:`~gridfoam.runner.StepResult.index```.
  Document shared behavior on the interface. Add an override docstring
  when a concrete class needs to explain a difference. Check both pages
  after building.
* Use ``Raises`` for errors callers can act on. Put derivations and
  OpenFOAM implementation details in ``Notes``.
* Show a short, self-contained ``Examples`` session when a choice is easier
  to see in code. Include imports and a result the reader can check.
  Run the example from the repository root. Keep full case walkthroughs
  in the user guide or examples section.

Adding a page
-------------

#. Create an ``.rst`` file in the appropriate section.
#. Add a unique label at the top when the page may be referenced externally.
#. Add the page to a ``toctree``.
#. Use ``:doc:`` for document links and double backticks for code identifiers.
#. Build the documentation and resolve every warning introduced by the change.

Build locally
-------------

.. code-block:: console

   $ make document

The generated HTML is written to ``docs/build``. Open
``docs/build/index.html`` and check navigation, code blocks, diagrams, and
cross-references in addition to checking the command's exit status.

By default, Sphinx reruns verification and validation scripts whose
plots are missing or older than their inputs. To preview text changes
when the plots are already available, use
``GRIDFOAM_SKIP_VALIDATION_PLOTS=1 make document``. To refresh every
plot, use ``GRIDFOAM_FORCE_VALIDATION_PLOTS=1 make document``.
Both commands stage the plots from the case directories.

Keeping architecture documentation current
------------------------------------------

* **Package ownership or dependencies** — update :doc:`architecture/packages`
  and the layer diagram in :doc:`architecture/index`.
* **Runtime behavior** — check the execution and state diagrams against
  :doc:`architecture/execution`. The three SVGs live in ``_static/`` as
  ``architecture-*.svg`` and work offline.
* **Data or design rules** — update :doc:`architecture/data_contracts`,
  :doc:`architecture/guidelines` or :doc:`architecture/interfaces`.
* **Extension steps** — update the relevant page in :doc:`extending/index`.
