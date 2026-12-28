Validation
==========

Choose a benchmark that matches the flow regime and quantity of interest.
Each case identifies its reference data and compares the prediction with
an experiment, correlation or published solution. Differences can reflect
the physical model, setup or numerical error. Use
:doc:`../verifications/index` to investigate numerical accuracy.

Run a comparison
----------------

Run one case from the repository root or use the Make target to run all
validations. Some are expensive. The shedding cylinder alone takes about
80 minutes on the reference CPU.

.. code-block:: console

   $ uv run python -m validations.flow.ghia_cavity.run
   $ make validation

Each case writes figures under its ``plots/`` directory and raises
``SystemExit`` if a comparison fails. See :doc:`../contributor_guide/documentation`
for how Sphinx refreshes the plots.

Laminar flow
------------

.. list-table::
   :header-rows: 1
   :widths: 24 30 46

   * - Case
     - Reference
     - Result
   * - :doc:`flow/ghia_cavity`
     - Ghia, Ghia & Shin (1982), centerline velocities
     - Mean gap 0.001 (:math:`u`) and 0.003 (:math:`v`) on
       :math:`41\times41`
   * - :doc:`flow/ghia_re1000`
     - Ghia, Ghia & Shin (1982), :math:`\mathrm{Re} = 1000`
     - Mean gap 0.014; peaks in place
   * - :doc:`flow/blasius`
     - Blasius similarity profile (Howarth's table)
     - Follows the profile; upwind thickens the layer slightly
   * - :doc:`flow/backward_step`
     - Katsoudas et al. (2025), Table 1, numerical reattachment
     - Reattachment within 1 %
   * - :doc:`flow/cylinder`
     - Dennis & Chang (1970) and others, :math:`\mathrm{Re} = 20, 40`
     - :math:`C_d` within 3 %, wake length within 6 % on :math:`D/32`
   * - :doc:`flow/cylinder_shedding`
     - Williamson (1996), :math:`\mathrm{Re} = 100`
     - St 0.165 (0.164); drag and lift amplitude 9 % low on :math:`D/16`

.. toctree::
   :hidden:

   flow/ghia_cavity
   flow/ghia_re1000
   flow/blasius
   flow/backward_step
   flow/cylinder
   flow/cylinder_shedding

Turbulence
----------

.. list-table::
   :header-rows: 1
   :widths: 24 30 46

   * - Case
     - Reference
     - Result
   * - :doc:`turbulence/channel`
     - Spalding's law of the wall, :math:`\mathrm{Re}_\tau = 1600`
     - Mean log-layer gap 0.88 (:math:`k`–:math:`\varepsilon`), 0.53
       (Spalart–Allmaras)
   * - :doc:`turbulence/flat_plate`
     - Skin-friction correlations (White; 1/7-power law)
     - :math:`C_f` within 3.7 % for
       :math:`2\times10^5 \le \mathrm{Re}_x \le 2\times10^6`
   * - :doc:`turbulence/backward_step`
     - Driver & Seegmiller (1985), experiment (:math:`x_r/H`, :math:`C_f`)
     - :math:`x_r/H` 3 % short (SST, :math:`C_f` MAE :math:`2.7\times10^{-4}`),
       17 % long (``realizableKE``), 15 % short (:math:`k`–:math:`\varepsilon`)

.. toctree::
   :hidden:

   turbulence/channel
   turbulence/flat_plate
   turbulence/backward_step

Heat transfer
-------------

.. list-table::
   :header-rows: 1
   :widths: 24 30 46

   * - Case
     - Reference
     - Result
   * - :doc:`heat/heated_cavity`
     - de Vahl Davis (1983), :math:`\mathrm{Ra} = 10^3`
     - Nusselt number within 1 %, velocity peaks 2 % low

.. toctree::
   :hidden:

   heat/heated_cavity
