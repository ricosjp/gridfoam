"""RAS / RANS transport grouped by the variables each model solves.

Each corrector names its source terms and solves them through
``TurbulenceTransportEquation``. Production adds a volume-integrated
source; destruction adds an implicit diagonal.
Import ``k_epsilon``, ``k_omega_sst`` or ``spalart_allmaras`` directly.
"""
