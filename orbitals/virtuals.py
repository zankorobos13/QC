"""Compact, sector-resolved correlation virtuals on the original UHF grid.

The auxiliary operator is P (h + J + omega**2*r**2/2) P, where P
projects out the occupied orbitals of the same (spin,m,parity) sector.
Only its low eigenvectors are used as a trial subspace. The *physical*
frozen Fock is then diagonalized in that subspace. No confinement is
added to the UHF energy, the Poisson equation or the CI integrals.
"""
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np
from scipy import sparse as sp
from scipy.linalg import eigh, cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from orbitals.basis import Orbital
from orbitals.eigensolver import _shift, orth
from scf.fock import Fock
from scf.system import Sector


def _counts(counts):
    if not isinstance(counts, Mapping):
        raise ValueError('counts must map (m, parity) to virtual orbital counts')
    out = {}
    for key, n in counts.items():
        if (not isinstance(key, tuple) or len(key) != 2
                or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral)
                       for x in key) or key[1] not in (-1, 1)):
            raise ValueError('sector key must be (integer m, parity +/-1)')
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n < 0:
            raise ValueError('virtual counts must be nonnegative integers')
        if n:
            out[tuple(map(int, key))] = int(n)
    return out


def _confined_subspace(fock, sector, count, occupied, omega):
    """Lowest constrained auxiliary eigenvectors via projected inverse.

    If L=A-shift*I and O contains orthonormal occupied columns, the
    inverse on O-perp is L^-1-L^-1 O (O.T L^-1 O)^-1 O.T L^-1.
    Its largest positive eigenvalues correspond to the lowest roots
    of the projected auxiliary operator (shift below its spectrum).
    """
    size = fock.grid.size
    if count >= size - occupied.shape[1]:
        raise ValueError(f'too many virtuals for sector {sector}')
    A = fock.local(sector) + sp.diags(0.5 * (omega * fock.grid.radius)**2,
                                      format='csc')
    shift = _shift(fock.system, sector)
    lu = splu(A - shift * sp.eye(size, format='csc'))
    if occupied.shape[1]:
        Y = lu.solve(occupied)
        gram = occupied.T @ Y
        factor = cho_factor((gram + gram.T) / 2)

        def inverse(x):
            y = lu.solve(x)
            return y - Y @ cho_solve(factor, occupied.T @ y)
    else:
        inverse = lu.solve
    op = LinearOperator(A.shape, matvec=inverse, dtype=np.float64)
    # Fixed initial vector makes repeated calculations reproducible up to
    # arbitrary phases and rotations within degenerate eigenspaces.
    v0 = np.random.default_rng(42).standard_normal(size)
    v0 -= occupied @ (occupied.T @ v0)
    values, vectors = eigsh(op, k=count, which='LA', v0=v0, tol=1e-12,
                           ncv=min(size, max(20, 2 * count + 8)))
    if np.min(values) <= 0:
        raise RuntimeError(f'nonpositive constrained inverse eigenvalue in {sector}')
    vectors -= occupied @ (occupied.T @ vectors)
    vectors = orth(vectors)
    # Check the projected auxiliary eigenproblem independently of the
    # inverse residual, which is not an energy residual.
    AV = A @ vectors
    AV -= occupied @ (occupied.T @ AV)
    projected = vectors.T @ AV
    residual = np.linalg.norm(AV - vectors @ projected, axis=0).max()
    if not np.isfinite(residual) or residual > 1e-6:
        raise RuntimeError(f'confined eigensolver residual {residual:g} in {sector}')
    return vectors


def _frequency(omega, label='omega'):
    if (isinstance(omega, (bool, np.bool_)) or not isinstance(omega, Real)
            or not np.isfinite(omega) or omega <= 0):
        raise ValueError(f'{label} must be positive and finite')
    return float(omega)


def _expand_profile(profile, omega):
    """Expand one row per |m| into signed sectors for the two spin channels."""
    if not isinstance(profile, (list, tuple)):
        raise ValueError('profile must be a sequence of rows indexed by |m|')
    counts, frequencies = {}, {}
    for k, row in enumerate(profile):
        if not isinstance(row, (tuple, list)) or len(row) not in (2, 3):
            raise ValueError(f'profile[{k}] must be (even, odd) or (even, odd, omega)')
        even, odd = row[:2]
        frequencies[k] = _frequency(row[2], f'profile[{k}] omega') if len(row) == 3 else omega
        for m in ((-k, k) if k else (0,)):
            counts[m, 1] = even
            counts[m, -1] = odd
    return counts, frequencies


def add_correlation_virtuals(result, counts_alpha=None, counts_beta=None, *,
                             omega=1.0, profile=None):
    """Replace virtuals, preserving the original converged UHF occupied orbitals.

    counts_alpha / counts_beta: mappings {(m, parity): number of *virtuals*}.
    If counts_beta is None, use the same virtual counts for both spins.
    Empty mappings and zero counts are allowed. No automatic global energy
    cutoff or symmetry completion is applied. Include +/-m explicitly.
    Alternatively pass profile=[(even, odd, omega), ...] indexed by |m|.
    Counts are per spin and per sign of m, with m=0 included once. The row
    frequency applies to both parities, both spins and both signs. Rows
    (even, odd) inherit the global omega. Frequencies are positive, in a.u.
    Example: add_correlation_virtuals(hf, profile=[(8, 6, 3.), (4, 2, 5.)]).

    Returned orbital energies are eigenvalues of the physical Fock projected
    into each retained virtual subspace, not auxiliary eigenvalues or full-grid
    canonical energies. Root labels of virtuals are unique within each sector,
    but do not identify full-grid canonical roots. The original UHF energy,
    occupied vectors, grid and Poisson operator are unchanged.
    """
    if not result.converged:
        raise ValueError('correlation virtuals require converged UHF')
    omega = _frequency(omega)
    frequencies = {}
    if profile is not None:
        if counts_alpha is not None or counts_beta is not None:
            raise ValueError('use either profile or explicit spin counts')
        counts_alpha, frequencies = _expand_profile(profile, omega)
    alpha = _counts(counts_alpha)
    beta = alpha if counts_beta is None else _counts(counts_beta)
    occupied = result.occupied
    groups = {s: [o for o in occupied if o.sector == s]
              for s in {o.sector for o in occupied}}
    coefficients = {s: np.column_stack([o.q for o in group])
                    for s, group in groups.items()}
    fock = Fock(result.system, result.grid, result.poisson, coefficients)
    output = list(occupied)
    for spin, counts in ((1, alpha), (-1, beta)):
        for (m, parity), count in sorted(counts.items()):
            sector = Sector(spin, m, parity)
            O = coefficients.get(sector, np.empty((result.grid.size, 0)))
            sector_omega = frequencies.get(abs(m), omega)
            V = _confined_subspace(fock, sector, count, O, sector_omega)
            FV = fock.apply(sector, V)
            Fvv = V.T @ FV
            energies, rotation = eigh((Fvv + Fvv.T) / 2)
            V = V @ rotation
            first_root = 1 + max((o.root for o in groups.get(sector, [])), default=-1)
            output.extend(Orbital(sector, first_root + i, float(e), V[:, i].copy())
                          for i, e in enumerate(energies))
    result.orbitals = sorted(output, key=lambda o: (-o.sector.spin, not o.occupied,
                                                    o.energy, o.sector, o.root))
    return result
