"""RAS / RANS transport grouped by the variables each model solves.

Each corrector assembles named finite-volume matrices directly. Production
adds a volume-integrated source; destruction adds an implicit diagonal.
Import ``k_epsilon``, ``k_omega_sst`` or ``spalart_allmaras`` directly.
"""
