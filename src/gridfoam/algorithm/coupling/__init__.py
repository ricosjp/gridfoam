"""Shared pressure–velocity stages of SIMPLE, PISO and PIMPLE.

The stage contracts live in :mod:`.interfaces`. One outer iteration is
:class:`~gridfoam.algorithm.coupling.iteration.CouplingIteration`::

    ITurbulenceModel.momentum_viscosity
    IMomentumPredictor.predict
    ICoupledStage.solve
    IPressureCorrector.correct
    IAfterPressureCorrection
    ITurbulenceModel.correct

Time history is a separate
:class:`~gridfoam.algorithm.coupling.interfaces.ITimeArchive`, run once
per PISO or PIMPLE step before the first iteration.
"""
