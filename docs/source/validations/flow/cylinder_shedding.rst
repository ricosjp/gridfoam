Vortex shedding behind a cylinder
=================================

The shedding frequency agrees with the experiment within 1%. Mean drag
and lift amplitude are about 9% below the published numerical values.

Results
-------

.. csv-table::
   :file: /_static/validations/flow/cylinder_shedding/lift.csv
   :header-rows: 1

.. figure:: /_static/validations/flow/cylinder_shedding/lift.png
   :width: 100%
   :align: center
   :alt: Drag, lift and upward mean crossings in the measurement window

   Seven upward crossings of mean lift delimit six complete periods.

The mean period is 6.06 in units of :math:`D/U`. Frequency is less
sensitive to the coarse wall spacing than the measured loads in this
comparison. For a separate grid study of steady drag, see :doc:`cylinder`.

**Checks**

At least five complete periods must fit in the measurement window.
The force bands allow for the coarse wall spacing.

Setup
-----

.. figure:: /_static/validations/flow_cylinder_shedding.svg
   :alt: Vortices shed alternately behind a cylinder, and the periodic lift coefficient.
   :align: center
   :width: 95%

   Vortices leave the two sides in turn, so the lift oscillates. Its
   period :math:`T` gives the Strouhal number.

The case reuses the domain, boundary conditions and immersed cylinder
of :doc:`cylinder`, with :math:`\nu = 0.01` and a wall spacing of
:math:`D/16`.

* Time stepping: PIMPLE with two outer and two pressure correctors and
  one non-orthogonal corrector, ``backward`` in time,
  :math:`\Delta t = 0.05`, run to :math:`t = 80`.
* Start: a small antisymmetric cross-flow disturbance in the near wake,
  so the shedding starts early instead of waiting for round-off.
* Measurement: the last 40 time units, shown in the lower panel. The period :math:`T` is the mean spacing of the
  upward crossings of the mean lift coefficient, and
  :math:`\mathrm{St} = D/(UT)`. The mean drag and the lift amplitude
  come from the same window. Seven upward crossings delimit six complete periods.

The references are for an unconfined cylinder: :math:`\mathrm{St} =
0.164` from experiments (Williamson 1996), and from computations a mean
:math:`C_d` of 1.33–1.35 and a lift amplitude near 0.33 (Park, Kwon &
Choi 1998). The side walls block 3.3 % of the slab, which raises all
three slightly.

Reproduce
---------

The table and plot use a saved 1600-step history. To regenerate both
from a fresh solve, run from the repository root. Allow about 80 minutes
on the reference CPU.

.. code-block:: console

   $ uv run python -m validations.flow.cylinder_shedding.run

References
----------

* C. H. K. Williamson,
  *Vortex dynamics in the cylinder wake*,
  Annual Review of Fluid Mechanics **28**, 477–539 (1996).
  https://doi.org/10.1146/annurev.fl.28.010196.002401

* J. Park, K. Kwon and H. Choi,
  *Numerical solutions of flow past a circular cylinder at Reynolds
  numbers up to 160*, KSME International Journal **12**, 1200–1205
  (1998). https://doi.org/10.1007/BF02942594
