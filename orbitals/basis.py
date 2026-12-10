"""Sector-labelled orbitals and the orthonormal UHF-based spin-orbital basis."""
from dataclasses import dataclass
from typing import TYPE_CHECKING
import numpy as np
from scf.system import Sector

if TYPE_CHECKING:
    from scf.uhf import UHFResult


@dataclass
class Orbital:
    sector: Sector
    root: int
    energy: float
    q: np.ndarray
    occupied: bool = False


@dataclass(frozen=True)
class OrbitalBasis:
    """Orthonormal spin-orbital basis of a converged UHF result.

    Virtuals may be full-grid canonical or semicanonical in a retained
    correlation subspace.

    Uses the same discrete Hamiltonian and Poisson operator as SCF.
    No spin or magnetic sectors are mixed during projection.
    """
    result: "UHFResult"
    orbitals: tuple[Orbital, ...]

    @property
    def n_orbitals(self):
        return len(self.orbitals)

    @property
    def energies(self):
        return np.array([orbital.energy for orbital in self.orbitals])

    @property
    def m_values(self):
        return np.array([orbital.sector.m for orbital in self.orbitals], dtype=int)

    @property
    def spin_values(self):
        return np.array([orbital.sector.spin for orbital in self.orbitals], dtype=int)

    @property
    def occupied_indices(self):
        return tuple(i for i, orbital in enumerate(self.orbitals) if orbital.occupied)

    def check_orthonormality(self, tolerance=1e-9):
        return np.linalg.norm(self.overlap() - np.eye(self.n_orbitals)) < tolerance

    def overlap(self):
        """Sector selection rules plus weighted-grid scalar products."""
        return np.array([[float(a.q @ b.q) if a.sector == b.sector else 0.0
                          for b in self.orbitals] for a in self.orbitals])


def build_orbital_basis(result):
    """Build the CI basis only AFTER the full-grid UHF calculation."""
    if not result.converged:
        raise ValueError('cannot build a basis from unconverged UHF orbitals')
    return OrbitalBasis(result, tuple(result.orbitals))
