"""One- and two-electron integrals in the canonical UHF spin-orbital basis.

Physicist convention: g[p,q,r,s] = <pq|1/r12|rs>. The integrals use
exactly the same discrete operators as the self-consistent UHF calculation.
"""
from functools import lru_cache

import numpy as np

from integrals.coulomb import allowed_transition, transition_potential, contract_potential
from orbitals.basis import OrbitalBasis, build_orbital_basis


class IntegralEngine:
    """On-demand integral provider; cache potentials instead of the full tensor."""

    def __init__(self, result, cache_size=128):
        self.basis = result if isinstance(result, OrbitalBasis) else build_orbital_basis(result)
        self.result = self.basis.result
        self.orbitals = self.basis.orbitals
        self.n = len(self.orbitals)
        self._potential = lru_cache(maxsize=cache_size)(self._make_potential)

    def _make_potential(self, q, s):
        return transition_potential(self.result.poisson, self.orbitals[q], self.orbitals[s])

    def one(self, p, q):
        """h[p,q] including the spin Zeeman term."""
        a, b = self.orbitals[p], self.orbitals[q]
        if a.sector != b.sector:
            return 0.0
        sector = a.sector
        system = self.result.system
        h = self.result.grid.hamiltonian(system.Z, system.B, sector.m,
                                         sector.spin, sector.parity)
        return float(a.q @ h @ b.q)

    def two(self, p, q, r, s):
        """Coulomb integral, with exact spin and spatial selection rules."""
        a, b, c, d = [self.orbitals[i] for i in (p, q, r, s)]
        if not allowed_transition(a, b, c, d):
            return 0.0
        return contract_potential(a, c, self._potential(*sorted((q, s))))

    def antisym(self, p, q, r, s):
        return self.two(p, q, r, s) - self.two(p, q, s, r)

    def determinant_energy(self, occ=None):
        """Energy of a determinant in this orbital basis."""
        if occ is None:
            occ = self.basis.occupied_indices
        occ = tuple(occ)
        one_electron = sum(self.one(i, i) for i in occ)
        two_electron = 0.5 * sum(self.antisym(i, j, i, j) for i in occ for j in occ)
        return one_electron + two_electron

    def one_electron_matrix(self):
        return np.array([[self.one(i, j) for j in range(self.n)] for i in range(self.n)])

    def coulomb_tensor(self, max_bytes=512 * 1024 ** 2):
        if 8 * self.n ** 4 > max_bytes:
            raise MemoryError('dense integrals exceed limit; use on-demand engine')
        g = np.zeros((self.n,) * 4)
        for p, q, r, s in np.ndindex(g.shape):
            g[p, q, r, s] = self.two(p, q, r, s)
        return g

    def dense(self, max_bytes=512 * 1024 ** 2):
        if 8 * (self.n ** 4 + self.n ** 2) > max_bytes:
            raise MemoryError('dense integrals exceed limit; use on-demand engine')
        return self.one_electron_matrix(), self.coulomb_tensor(max_bytes)

    def export(self, path, max_bytes=512 * 1024 ** 2):
        h, g = self.dense(max_bytes)
        np.savez_compressed(
            path, h=h, g=g,
            spin=self.basis.spin_values,
            m=self.basis.m_values,
            parity=np.array([o.sector.parity for o in self.orbitals]),
            occupied=np.array([o.occupied for o in self.orbitals]),
            orbital_energies=self.basis.energies,
            n_alpha=self.result.system.n_alpha,
            n_beta=self.result.system.n_beta,
            energy=self.result.total_energy,
        )


def build_one_electron_matrix(basis):
    """Project the discrete one-electron Hamiltonian onto a UHF basis."""
    return IntegralEngine(basis).one_electron_matrix()


def build_coulomb_tensor(basis, max_bytes=512 * 1024 ** 2):
    """Build the full spin-orbital tensor after SCF, for small CI bases only."""
    return IntegralEngine(basis).coulomb_tensor(max_bytes=max_bytes)
