gridfoam
========

gridfoam simulates incompressible flow on hierarchical grids using the
finite-volume method. Its PyTorch implementation also lets you differentiate
simulation results for sensitivity analysis and optimization.

* **First simulation** — :doc:`user_guide/quickstart` walks through a cavity
  case on CPU. Choose another case from :doc:`examples/index`.
* **Python workflows** — :doc:`user_guide/usage` shows how to control a run.
  See :doc:`user_guide/differentiation` for gradients and optimization.
* **Interpreting results** — :doc:`user_guide/numerical_validation` explains
  what the numerical checks establish.
* **Help with a run** — see :doc:`user_guide/troubleshooting` or
  :doc:`release_notes/migration` for recent API changes.
* **Extending gridfoam** — use the :doc:`api_reference/index` to find a
  specific interface and the :doc:`contributor_guide/index` to change it.

.. toctree::
   :maxdepth: 2

   user_guide/index
   examples/index
   verifications/index
   validations/index
   performance/index
   api_reference/index
   contributor_guide/index
   release_notes/index
