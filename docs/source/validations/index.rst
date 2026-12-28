Validation
==========

Choose a flow regime and a quantity to compare. Check the reference
type before interpreting the difference. A match to a numerical
benchmark tests agreement between calculations. Experiments also
reflect uncertainty in the measurements and the physical setup.

The limits on each page detect regressions for that case. The
:doc:`Ahmed body <flow/ahmed_body>` deliberately reports a large discrepancy
without an accuracy threshold. For numerical error studies, see
:doc:`../verifications/index`. For runnable setups, see :doc:`../examples/index`.

Laminar flow
------------

.. list-table::
   :header-rows: 1
   :widths: 24 30 46

   * - Case
     - Reference
     - Result
   * - :doc:`flow/ghia_cavity`
     - Numerical, Ghia, Ghia & Shin (1982), centerline velocities
     - Mean gap 0.001 (:math:`u`) and 0.003 (:math:`v`) on
       :math:`41\times41`
   * - :doc:`flow/ghia_re1000`
     - Numerical, Ghia, Ghia & Shin (1982), :math:`\mathrm{Re} = 1000`
     - Mean gap 0.014; peaks in place
   * - :doc:`flow/blasius`
     - Blasius similarity profile (Howarth's table)
     - Follows the profile; upwind thickens the layer slightly
   * - :doc:`flow/backward_step`
     - Armaly et al. (1983), laminar reattachment
     - Reattachment within 1 %
   * - :doc:`flow/cylinder`
     - Numerical and experimental, :math:`\mathrm{Re} = 20, 40`
     - :math:`C_d` within 3 %, wake length within 6 % on :math:`D/32`
   * - :doc:`flow/cylinder_shedding`
     - Measured frequency, computed loads, :math:`\mathrm{Re} = 100`
     - St 0.165 (0.164); drag and lift amplitude 9 % low on :math:`D/16`
   * - :doc:`flow/oscillating_cylinder`
     - Numerical force coefficients, Uzunoğlu et al. (2001)
     - Drag 15.5% low and added mass 5.5% low

.. toctree::
   :caption: Laminar flow
   :hidden:

   flow/ghia_cavity
   flow/ghia_re1000
   flow/blasius
   flow/backward_step
   flow/cylinder
   flow/cylinder_shedding
   flow/oscillating_cylinder

Turbulence
----------

.. list-table::
   :header-rows: 1
   :widths: 24 30 46

   * - Case
     - Reference
     - Result
   * - :doc:`turbulence/channel`
     - Wall law at Reτ = 1600 and Lee & Moser DNS at Reτ = 182.088
     - Mean log-layer gap 0.88 (:math:`k`–:math:`\varepsilon`), 0.53
       (Spalart–Allmaras). Mean gap to DNS 0.214 at the lower Reτ.
   * - :doc:`turbulence/flat_plate`
     - Skin-friction correlations (White; 1/7-power law)
     - :math:`C_f` within 3.7 % for
       :math:`2\times10^5 \le \mathrm{Re}_x \le 2\times10^6`
   * - :doc:`turbulence/backward_step`
     - Driver & Seegmiller (1985), experiment (:math:`x_r/H`, :math:`C_f`)
     - :math:`x_r/H` 3 % short (SST, :math:`C_f` MAE :math:`2.7\times10^{-4}`),
       17 % long (``realizableKE``), 15 % short (:math:`k`–:math:`\varepsilon`)
   * - :doc:`flow/ahmed_body`
     - Wind tunnel, 25-degree rear slant at 40 m/s
     - Drag 77.6% high. Diagnostic only.

.. toctree::
   :caption: Turbulence
   :hidden:

   turbulence/channel
   turbulence/flat_plate
   turbulence/backward_step
   flow/ahmed_body

Heat transfer
-------------

.. list-table::
   :header-rows: 1
   :widths: 24 30 46

   * - Case
     - Reference
     - Result
   * - :doc:`heat/heated_cavity`
     - Numerical, de Vahl Davis (1983), Ra from 1,000 to 100,000
     - Mean Nusselt number 1.01% to 4.93% high

.. toctree::
   :caption: Heat transfer
   :hidden:

   heat/heated_cavity

Run a comparison
----------------

Run one case from the repository root or use the Make target to run all
validations. Some are expensive. The shedding cylinder alone takes about
80 minutes on the reference CPU.

.. code-block:: console

   $ uv run python -m validations.flow.ghia_cavity.run
   $ make validation

The scripts save plots and comparison tables under ``plots/``.
A failed numerical check exits with a nonzero status. See
:doc:`../contributor_guide/documentation` for how Sphinx collects results.
