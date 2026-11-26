Field transfer on remeshing
===========================

Path
  ``verifications/consistency/remesh_transfer/``

Purpose
-------

Quantify what a remesh preserves. A moving body rebuilds the octree and
copies every cell value from the nearest old cell
(``CellFieldTransfer``); this case measures that copy.

Method
------

.. figure:: /_static/verifications/consistency_remesh_transfer.svg
   :alt: Old mesh with a refined box and new mesh with the box moved; each new cell copies the nearest old cell.
   :align: center
   :width: 85%

   When the refined box moves, each new cell copies the value of the
   nearest old cell. Values are copied, not averaged, so the total
   :math:`\sum q V` changes where the cell sizes change.

A smooth field :math:`q = \sin(\pi x)\sin(\pi y) + x/2` on the unit
square is transferred from a mesh with the box
:math:`[0.25, 0.5]^2` refined once to a mesh with the box moved to
:math:`[0.5, 0.75]^2`, on 16 to 128 root cells. A constant field is
transferred as well, and on 32 cells the box is moved back and forth 20
times.

Results
-------

.. figure:: /_static/verifications/consistency/remesh_transfer/transfer.png
   :alt: Change of the total and field error against cell size, and drift of the total over repeated remeshes
   :align: center
   :width: 100%

   Left: relative change of :math:`\sum q V` and the field error after one
   remesh. Right: change of the total over 20 back-and-forth remeshes.

.. list-table::
   :header-rows: 1

   * - Root cells
     - Change of the total
     - L2 field error
   * - 16
     - :math:`2.1\times10^{-3}`
     - :math:`1.0\times10^{-2}`
   * - 32
     - :math:`8.3\times10^{-4}`
     - :math:`5.1\times10^{-3}`
   * - 64
     - :math:`3.7\times10^{-4}`
     - :math:`2.6\times10^{-3}`
   * - 128
     - :math:`2.2\times10^{-4}`
     - :math:`1.3\times10^{-3}`
   * - Order
     - 1.10
     - 0.99

How to read the figure
  The transfer keeps constants exactly and never leaves the range of the
  old values. It is not conservative: the total changes by an amount
  that is first order in the cell size, and so is the field error. The
  change does not accumulate: after the first round trip the mapping
  returns the same values, so 20 round trips change the total by the
  same :math:`8.3\times10^{-4}` as one. A run that remeshes often should
  therefore expect a first-order, non-growing loss of conservation in
  each region the refinement passes through.

What good looks like
  The script fails if a constant changes, a value leaves the old range,
  the order of either error drops below 0.9, or 20 round trips drift the
  total more than twice as far as one.

Run::

    uv run python verifications/consistency/remesh_transfer/run.py
