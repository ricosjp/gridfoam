Vortex shedding behind a cylinder
=================================

Path
  ``validations/flow/cylinder_shedding/``

Purpose
-------

Check the frequency and the forces of periodic vortex shedding behind an
immersed circular cylinder at :math:`\mathrm{Re} = 100` with the
transient solver.

Method
------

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
* Measurement: the last 40 time units, about seven periods (shaded in
  the figure below). The period :math:`T` is the mean spacing of the
  upward crossings of the mean lift coefficient, and
  :math:`\mathrm{St} = D/(UT)`. The mean drag and the lift amplitude
  come from the same window. Seven upward crossings delimit six complete periods.

The references are for an unconfined cylinder: :math:`\mathrm{St} =
0.164` from experiments (Williamson 1996), and from computations a mean
:math:`C_d` of 1.33–1.35 and a lift amplitude near 0.33 (Park, Kwon &
Choi 1998). The side walls block 3.3 % of the slab, which raises all
three slightly.

Results
-------

.. figure:: /_static/validations/flow/cylinder_shedding/lift.png
   :alt: Drag and lift coefficient histories with the analyzed window shaded
   :align: center
   :width: 100%

   Drag and lift histories; the analyzed window is shaded.

.. list-table::
   :header-rows: 1

   * - Quantity
     - gridfoam (:math:`D/16`)
     - Reference
   * - :math:`\mathrm{St}`
     - 0.165
     - 0.164
   * - Mean :math:`C_d`
     - 1.21
     - 1.33–1.35
   * - Lift amplitude
     - 0.30
     - 0.33

How to read the figure
  The shedding frequency matches the experiments. The drag and the lift
  amplitude are about 9 % low, as the steady drag on the same
  :math:`D/16` mesh is 7–8 % low in :doc:`cylinder`, where it converges
  towards the references as the wall spacing falls. The lift amplitude
  still grows slightly until :math:`t \approx 50`; extending the run to
  :math:`t = 105` changes none of the three values by more than 0.2 %.

What good looks like
  The script fails if :math:`\mathrm{St}` leaves :math:`[0.155, 0.180]`,
  the mean :math:`C_d` leaves :math:`[1.15, 1.45]`, the lift amplitude
  leaves :math:`[0.25, 0.42]`, or fewer than five periods fall in the
  window. The drag band is wide because of the :math:`D/16` spacing.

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

Run (about 80 minutes on a CPU)::

    uv run python -m validations.flow.cylinder_shedding.run
