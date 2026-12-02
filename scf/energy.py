"""Total electronic energy of a frozen UHF occupied space."""
import numpy as np


def calculate_electronic_energy(fock):
    """E = 1/2 sum_i <q_i | h + F | q_i> in weighted coordinates."""
    fock_sum = 0.0
    one_electron_sum = 0.0
    for sector, C in fock.occupied.items():
        h = fock.grid.hamiltonian(fock.system.Z, fock.system.B,
                                  sector.m, sector.spin, sector.parity)
        one_electron_sum += float(np.sum(C * (h @ C)))
        fock_sum += float(np.sum(C * fock.apply(sector, C)))
    return 0.5 * (fock_sum + one_electron_sum)
