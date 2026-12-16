"""Projected Slater--Condon operator for an arbitrary selected CI space."""
from array import array
from math import comb
from numbers import Integral

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator

from ci.excitation import determinant_excitations
from ci.slater_condon import SlaterCondon
from ci.space import SCISpace


def real_vector(c, size):
    """Check a real vector in local determinant order."""
    x = np.asarray(c)
    if np.iscomplexobj(x):
        raise TypeError('CI coefficients must be real')
    x = np.asarray(x, dtype=float)
    if x.shape != (size,) or not np.isfinite(x).all():
        raise ValueError('expected a finite vector of length n_determinants')
    return x


class SelectedSigma:
    """Apply P_V H P_V without enumerating the FCI basis.

    Cache one triangle in CSR up to cache_bytes (payload only). If the
    triangle does not fit, regenerate connections on each matvec. Zero
    disables storage of edges. Diagonal and lookup require O(len(V)).
    """

    dtype = np.dtype(float)

    def __init__(self, space: SCISpace, engine=None, *, cache_bytes=64 * 1024**2):
        if not isinstance(space, SCISpace):
            raise TypeError('SelectedSigma requires SCISpace')
        if isinstance(cache_bytes, bool) or not isinstance(cache_bytes, Integral) or cache_bytes < 0:
            raise ValueError('cache_bytes must be a nonnegative integer')
        self.space = space
        self.sc = SlaterCondon(space, engine)
        n = space.n_determinants
        self.shape = (n, n)
        self._indices = {d: i for i, d in enumerate(space)}
        self._dets = tuple(self._indices)
        na, nb = space.n_alpha, space.n_beta
        va, vb = space.n_orbitals_alpha - na, space.n_orbitals_beta - nb
        substitutions = (na*va + nb*vb + na*va*nb*vb
                         + comb(na, 2)*comb(va, 2) + comb(nb, 2)*comb(vb, 2))
        self._pairwise = n < substitutions
        self._diag = np.fromiter((self.sc.diagonal(d) for d in self._indices), float, n)
        self._upper = self._build_triangle(int(cache_bytes))
        self.cached_bytes = 0 if self._upper is None else sum(
            a.nbytes for a in (self._upper.data, self._upper.indices, self._upper.indptr))

    def _edges(self, j, ket):
        # Sparse selections can be much smaller than the substitution
        # list. Bit differences then avoid generating external addresses.
        if self._pairwise:
            for i in range(j + 1, len(self._dets)):
                a, b = self._dets[i]
                if (a ^ ket[0]).bit_count() + (b ^ ket[1]).bit_count() <= 4:
                    value = self.sc.element((a, b), ket)
                    if value:
                        yield i, value
            return
        for exc in determinant_excitations(self.space, *ket):
            i = self._indices.get(exc.target)
            if i is not None and i > j:
                value = self.sc.element_from_excitation(ket, exc)
                if value:
                    yield i, value

    def _build_triangle(self, budget):
        n = self.shape[0]
        if (n + 1) * 4 > budget or n >= 2**31:
            return None
        indptr = np.zeros(n + 1, dtype=np.int32)
        indices, values = array('i'), array('d')
        capacity = min((budget - indptr.nbytes) // 12, 2**31 - 1)
        for j, ket in enumerate(self._indices):
            for i, value in self._edges(j, ket):
                if len(values) >= capacity:
                    return None
                indices.append(i)
                values.append(value)
            indptr[j + 1] = len(values)
        return csr_matrix((np.asarray(values), np.asarray(indices), indptr), shape=self.shape)

    def diagonal(self):
        return self._diag.copy()

    def matvec(self, c):
        """Return sigma in the original SCISpace order."""
        c = real_vector(c, self.shape[0])
        out = self._diag * c
        if self._upper is not None:
            return out + self._upper @ c + self._upper.T @ c
        for j, ket in enumerate(self._indices):
            for i, value in self._edges(j, ket):
                out[i] += value * c[j]
                out[j] += value * c[i]
        return out

    __call__ = matvec

    def aslinearoperator(self):
        def apply(c):
            return self.matvec(c.reshape(-1))
        return LinearOperator(self.shape, matvec=apply, rmatvec=apply, dtype=self.dtype)
