"""One-electron spectra and canonical orbitals of a converged UHF Fock."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from grid.mesh import Grid, GridSettings
from orbitals.basis import Orbital
from orbitals.eigensolver import low_eigen, _shift, canonical
from scf.fock import Fock
from scf.system import ElectronicSystem, Sector


@dataclass(frozen=True)
class OrbitalSet:
    """One-electron eigenvectors in a single (spin, m, parity) sector.

    Columns of coefficients are weighted grid amplitudes q. The metric in
    these coordinates is the identity; this is not a FEM OrbitalSet.
    """

    grid: Grid
    sector: Sector
    energies: np.ndarray
    coefficients: np.ndarray
    residual_norms: np.ndarray

    @property
    def m(self):
        return self.sector.m

    @property
    def n_orbitals(self):
        return len(self.energies)

    def orthonormality_error(self):
        overlap = self.coefficients.T @ self.coefficients
        return float(np.linalg.norm(overlap - np.eye(self.n_orbitals)))

    def check_orthonormality(self, tolerance=1e-9):
        return self.orthonormality_error() < tolerance

    @property
    def orbitals(self):
        return [Orbital(self.sector, i, float(energy), self.coefficients[:, i])
                for i, energy in enumerate(self.energies)]


def _solve_sector(grid, system, sector, count):
    hamiltonian = grid.hamiltonian(system.Z, system.B, sector.m,
                                  sector.spin, sector.parity)
    energies, coefficients = low_eigen(hamiltonian, count, _shift(system, sector))
    residuals = hamiltonian @ coefficients - coefficients * energies
    return OrbitalSet(grid, sector, energies, coefficients,
                      np.linalg.norm(residuals, axis=0))


def solve_one_electron(Z, B=0.0, m=0, spin=-1, parity=1, n_orbitals=1,
                       grid=GridSettings()):
    """Solve one sector and return (grid, orbitals)."""
    mesh = grid if isinstance(grid, Grid) else Grid(grid)
    sector = Sector(spin, m, parity)
    system = ElectronicSystem(Z=Z, B=B, n_alpha=int(spin == 1),
                              n_beta=int(spin == -1))
    orbital_set = _solve_sector(mesh, system, sector, n_orbitals)
    return mesh, orbital_set.orbitals


def solve_orbitals(grid, Z, B=0.0, m=(0,), n_orbitals=1, *, spin=-1, parity=1):
    """Return a list of OrbitalSet objects in the specified m order.

    n_orbitals can be a scalar or one count per sector. Used for diagnostic
    one-electron spectra; full-grid UHF does not truncate to this basis.
    """
    m_values = (m,) if isinstance(m, Integral) else tuple(m)
    counts = ((n_orbitals,) * len(m_values) if isinstance(n_orbitals, Integral)
              else tuple(n_orbitals))
    if not m_values or len(m_values) != len(counts) or len(set(m_values)) != len(m_values):
        raise ValueError('one orbital count per distinct m is required')
    if any(isinstance(v, bool) or not isinstance(v, Integral) for v in m_values):
        raise ValueError('m values must be integers')
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in counts):
        raise ValueError('orbital counts must be positive integers')
    mesh = grid if isinstance(grid, Grid) else Grid(grid)
    system = ElectronicSystem(Z=Z, B=B, n_alpha=int(spin == 1),
                              n_beta=int(spin == -1))
    return [_solve_sector(mesh, system, Sector(spin, int(mm), parity), int(n))
            for mm, n in zip(m_values, counts)]


def add_virtuals(result, n_alpha=None, n_beta=None, sectors=None, tol=2e-7):
    """Build canonical virtual orbitals from the converged full-grid Fock."""
    occupations = result.configuration.occupations()
    coefficients = {
        sector: np.column_stack([o.q for o in result.occupied if o.sector == sector])
        for sector in occupations
    }
    fock = Fock(result.system, result.grid, result.poisson, coefficients)
    output = []
    for spin, count in ((1, n_alpha), (-1, n_beta)):
        occupied_spin = [o for o in result.occupied if o.sector.spin == spin]
        if count is None:
            output.extend(occupied_spin)
            continue
        if not isinstance(count, int) or count < len(occupied_spin):
            raise ValueError('orbital count below electron count')
        if count == len(occupied_spin):
            output.extend(occupied_spin)
            continue

        # All occupied sectors are included even if the virtual pool is restricted.
        allowed = sectors if sectors is not None else [
            (m, parity) for m in (-2, -1, 0, 1, 2) for parity in (1, -1)
        ]
        pool = sorted(
            {s for s in occupations if s.spin == spin}
            | {Sector(spin, m, parity) for m, parity in allowed}
        )
        candidates = []
        occupied = []
        n_virtual = count - len(occupied_spin)
        for sector in pool:
            roots = occupations.get(sector, [])
            n_eigenpairs = max(n_virtual + len(roots), max(roots, default=-1) + 1)
            energies, vectors, _ = canonical(fock, sector, n_eigenpairs, tol=tol)
            for i, energy in enumerate(energies):
                orbital = Orbital(sector, i, float(energy), vectors[:, i], i in roots)
                if orbital.occupied:
                    occupied.append(orbital)
                else:
                    candidates.append(orbital)
        output.extend(occupied + sorted(candidates, key=lambda o: o.energy)[:n_virtual])

    result.orbitals = sorted(output, key=lambda o: (-o.sector.spin, not o.occupied, o.energy))
    return result
