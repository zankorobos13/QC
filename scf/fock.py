"""Matrix-free UHF Fock operator, total energy and exchange compression."""

import numpy as np
from scipy import sparse as sp
from scipy.linalg import eigh
from scf.density import build_density
from scf.energy import calculate_electronic_energy


class Fock:
    """Frozen Fock operator F = h + J - K for a set of occupied orbitals.

    Each column of ``occupied[sector]`` is an orthonormal weighted grid
    vector q = sqrt(2w) u. The Poisson engine is shared by all sectors.
    """

    def __init__(self, system, grid, poisson, occupied):
        self.system = system
        self.grid = grid
        self.poisson = poisson
        self.occupied = occupied
        self._local = {}
        density = build_density(grid, occupied)
        self.J = poisson.solve(density, 0, 1)

    def local(self, s):
        """Sparse local part h + J, cached separately for each sector."""
        if s not in self._local:
            h = self.grid.hamiltonian(self.system.Z, self.system.B, s.m, s.spin, s.parity)
            self._local[s] = h + sp.diags(self.J, format='csc')
        return self._local[s]

    def exchange(self, s, X):
        """Apply K to one vector or a block; exchange acts only at equal spin."""
        X = np.asarray(X)
        one_vector = X.ndim == 1
        if one_vector:
            X = X[:, None]
        Y = np.zeros_like(X)
        for occupied_sector, C in self.occupied.items():
            if occupied_sector.spin != s.spin:
                continue
            k = abs(occupied_sector.m - s.m)
            parity = occupied_sector.parity * s.parity
            for c in C.T:
                for j, x in enumerate(X.T):
                    Y[:, j] += c * self.poisson.pair(c, x, k, parity)
        return Y[:, 0] if one_vector else Y

    def apply(self, s, X):
        return self.local(s) @ X - self.exchange(s, X)

    def compressed(self, s, X):
        """Signed ACE approximation to -K, exact on the retained subspace."""
        K = self.exchange(s, X)
        matrix = (X.T @ K + K.T @ X) / 2
        eigenvalues, vectors = eigh(matrix)
        threshold = max(1e-12, np.max(np.abs(eigenvalues), initial=0) * 1e-11)
        keep = np.abs(eigenvalues) > threshold
        W = K @ vectors[:, keep] / np.sqrt(np.abs(eigenvalues[keep]))
        return (W, -np.sign(eigenvalues[keep]))

    def energy(self):
        return calculate_electronic_energy(self)

    def residual(self):
        """Maximum sector norm of the occupied/virtual Fock coupling."""
        residuals = []
        for s, C in self.occupied.items():
            Y = self.apply(s, C)
            residuals.append(np.linalg.norm(Y - C @ (C.T @ Y)))
        return float(max(residuals))
