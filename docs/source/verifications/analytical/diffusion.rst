Scalar diffusion
================

Path
  ``verifications/analytical/diffusion/``

Purpose
-------

Check the combination of ``fvm::ddt`` and ``fvm::laplacian`` on an
unsteady scalar with a known exponential decay.

Method
------

.. figure:: /_static/verifications/analytical_diffusion.svg
   :alt: Zero-temperature endpoints beside a separate graph of the initial sine temperature and its decay.
   :align: center
   :width: 100%

   Left: the spatial interval. Right: the initial temperature (dashed) and
   analytical profiles at the three times sampled in Results. Curve height
   represents temperature.

Solve

.. math::

   \frac{\partial T}{\partial t}
   = \nu \frac{\partial^2 T}{\partial x^2}
   \quad\text{on}\quad
   x \in [0, 1],

with :math:`T = 0` at both ends and :math:`\nu = 1`.  The mode
:math:`\sin(\pi x)` then decays as

.. math::

   T(x, t) = \sin(\pi x)\,\mathrm{e}^{-\pi^2 t}.

Euler time marching is compared to the exact profile at selected times.

Results
-------

.. figure:: /_static/verifications/analytical/diffusion/decay.png
   :alt: Diffusing sine profiles at several times
   :align: center
   :width: 80%

   Spatial profiles at the sampled times.

How to read the figure
  Each pair of curves is numerical versus exact at one time.  Amplitude
  falls as :math:`\mathrm{e}^{-\pi^2 t}` while the shape stays a half
  sine.

What good looks like
  Numerical markers follow the analytical lines.  Too-slow decay means
  the diffusivity or the time scheme is wrong; a change of shape means
  the Laplacian or boundary treatment is wrong.

Run::

    uv run python verifications/analytical/diffusion/run.py
