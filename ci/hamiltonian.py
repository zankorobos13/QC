"""Explicit real CI Hamiltonian for small reference FCI and SCI calculations.

H[i, j] = <determinant(i)|H|determinant(j)> in local CI-vector order.
For unrestricted FCI, index == Olsen address. Fixed-M FCI and SCI use
compact indices. No coefficient blocks, link tables or sigma algorithms.
"""
from numbers import Integral

import numpy as np

from ci.excitation import determinant_excitations
from ci.slater_condon import SlaterCondon
from ci.space import CISpace
from integrals.tensor import IntegralEngine


def build_ci_hamiltonian(space: CISpace, engine: IntegralEngine | None = None,
                         *, max_bytes: int = 512 * 1024**2) -> np.ndarray:
    """Build the dense real symmetric Hamiltonian projected onto ``space``.

    Evaluate each diagonal and potentially nonzero unordered pair once.
    Only internal single/double excitations conserving total M are visited;
    IntegralEngine handles the remaining spin and parity selection rules.
    No numerical screening threshold is applied. The integral provider must
    obey the real Hermitian and magnetic selection conventions of IntegralEngine.
    An empty space returns an empty (0, 0) matrix.

    max_bytes limits the matrix allocation alone, not integral caches or
    eigensolver workspace. Use a matrix-free algorithm for large CI spaces.
    """
    if (isinstance(max_bytes, (bool, np.bool_))
            or not isinstance(max_bytes, Integral) or max_bytes < 0):
        raise ValueError('max_bytes must be a nonnegative integer')
    n = space.n_determinants
    required = n * n * np.dtype(np.float64).itemsize
    if required > max_bytes:
        raise MemoryError(f'dense CI Hamiltonian requires {required:,} bytes '
                          f'(limit {max_bytes:,}); use a smaller CI space')
    sc = SlaterCondon(space, engine)
    H = np.zeros((n, n), dtype=np.float64)
    for j, source in enumerate(space.iter_determinants()):
        H[j, j] = sc.diagonal(source)
        for exc in determinant_excitations(space, *source, internal_only=True):
            i = space.index(*exc.target)
            if i > j:
                value = sc.element_from_excitation(source, exc)
                H[i, j] = H[j, i] = value
    return H
