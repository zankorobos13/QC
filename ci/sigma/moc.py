"""Direct FCI by the minimal operation-count method (Helgaker et al. 11.8.4).

Real UHF spin orbitals, physicist integrals g[p,q,r,s]=<pq|rs>.
Same-spin one/two-electron terms are combined in sparse string Hamiltonians.
The mixed term is sum_pq E_alpha[pq] C G_beta[pq].T, with gather/scatter
on only the nonzero alpha links. No determinant Hamiltonian is constructed.
Fixed-M vectors are embedded in the full Olsen rectangle and projected back.
"""
from functools import lru_cache
from itertools import combinations
from numbers import Integral

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator

from ci.excitation import build_link_table, single_excitations, double_excitations
from ci.space import FCISpace, occupied_indices
from integrals.tensor import IntegralEngine


def _limit(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return int(value)


def _string_hamiltonian(strings, orbitals, engine):
    """H_spin = h + same-spin Coulomb/exchange, in full string order.

    Use Slater--Condon on one spin string, not on determinant pairs.
    Equivalent to the k and G terms of (11.8.24)-(11.8.38) combined.
    """
    k = len(orbitals)
    m = strings.m_values
    n = strings.n_strings
    h = np.array([[engine.one(p, q) for q in orbitals] for p in orbitals])

    @lru_cache(maxsize=65536)
    def antisym(p, q, r, s):
        return engine.antisym(orbitals[p], orbitals[q], orbitals[r], orbitals[s])

    def v(p, q, r, s):
        # Canonicalize antisymmetrized pair indices; real Hermitian integrals.
        if p == q or r == s:
            return 0.0
        sign = 1
        if p > q:
            p, q = q, p
            sign = -sign
        if r > s:
            r, s = s, r
            sign = -sign
        if (p, q) > (r, s):
            p, q, r, s = r, s, p, q
        return sign * antisym(p, q, r, s)

    rows, cols, values = [], [], []

    def add(i, j, x):
        if x != 0.0:
            rows.append(i); cols.append(j); values.append(x)
            if i != j:
                rows.append(j); cols.append(i); values.append(x)

    for j, mask in enumerate(strings):
        occ = tuple(occupied_indices(mask))
        add(j, j, sum(h[p, p] for p in occ) +
            sum(v(p, q, p, q) for p, q in combinations(occ, 2)))
        for p, q, target, sign in single_excitations(mask, k):
            if m[p] != m[q]:
                continue
            i = strings.address(target)
            if i > j:
                add(i, j, sign * (h[p, q] + sum(v(p, t, q, t) for t in occ if t != q)))
        for p, q, r, s, target, sign in double_excitations(mask, k):
            if m[p] + m[q] != m[r] + m[s]:
                continue
            i = strings.address(target)
            if i > j:
                add(i, j, sign * v(p, q, r, s))
    antisym.cache_clear()
    return csr_matrix((np.asarray(values, dtype=float), (rows, cols)), shape=(n, n))


class _Links:
    """Group E_pq transitions by orbital pair, source and destination."""
    def __init__(self, strings):
        table = build_link_table(strings)
        n, l, _ = table.shape
        flat = table.reshape(-1, 4)
        src = np.repeat(np.arange(n, dtype=np.intp), l)
        k = strings.n_orbitals
        pair = flat[:, 0].astype(np.intp) * k + flat[:, 1]
        order = np.argsort(pair, kind='stable')
        ids, starts, counts = np.unique(pair[order], return_index=True, return_counts=True)
        self.pairs = tuple(divmod(int(i), k) for i in ids)
        self.groups = tuple((src[idx], flat[idx, 2].astype(np.intp), flat[idx, 3].astype(float))
                            for start, count in zip(starts, counts)
                            for idx in (order[start:start + count],))
        # Map beta links onto unique CSR positions. Diagonal number operators
        # from different occupied orbitals contribute to the same position.
        dst = flat[:, 2].astype(np.intp)
        structure = csr_matrix((np.ones(len(src)), (dst, src)), shape=(n, n))
        self.indptr = structure.indptr
        self.indices = structure.indices
        self.n = n
        self.nnz = structure.nnz
        if len(src):
            keys = np.repeat(np.arange(n, dtype=np.intp), np.diff(self.indptr)) * n + self.indices
            self.slots = np.searchsorted(keys, dst * n + src)
            self.pair_index = np.searchsorted(ids, pair)
        else:
            self.slots = self.pair_index = np.empty(0, dtype=np.intp)
        self.signs = flat[:, 3].astype(float)

    def contract(self, integrals):
        """G[I,J] = sum_rs integrals[rs] <I|E_rs|J>."""
        data = np.bincount(self.slots, weights=self.signs * integrals[self.pair_index],
                           minlength=self.nnz).astype(float, copy=False)
        # Do not eliminate zeros on the shared CSR structure in place.
        G = csr_matrix((data, self.indices.copy(), self.indptr.copy()), shape=(self.n, self.n))
        G.eliminate_zeros()
        return G


class MOC:
    """Reusable real matrix-free FCI Hamiltonian contraction.

    ``matvec(c)`` accepts a flat vector in the space's existing local order.
    ``diagonal()`` provides H_II for Davidson preconditioning. ``aslinearoperator``
    exposes the same action to SciPy. SCI is deliberately not supported.

    The mixed orbital-pair integrals are evaluated once, not on each matvec.
    ``cache_bytes`` caps the retained CSR payloads G[pq] (not Python overhead).
    ``max_integral_bytes`` caps the dense active mixed-pair integral array.
    ``max_workspace_bytes`` checks four full float64 coefficient rectangles;
    it is not a bound on total process memory or eigensolver storage.
    """
    def __init__(self, space: FCISpace, engine=None, *, cache_bytes=64 * 1024**2,
                 max_integral_bytes=512 * 1024**2, max_workspace_bytes=512 * 1024**2):
        if not isinstance(space, FCISpace):
            raise TypeError('MOC requires FCISpace, not selected CI')
        self.space = space
        self.engine = IntegralEngine(space.basis) if engine is None else engine
        if self.engine.basis is not space.basis:
            raise ValueError('integral engine and CI space must share the same orbital basis')
        self.cache_bytes = _limit(cache_bytes, 'cache_bytes')
        max_integral_bytes = _limit(max_integral_bytes, 'max_integral_bytes')
        max_workspace_bytes = _limit(max_workspace_bytes, 'max_workspace_bytes')
        self.shape = (space.n_determinants, space.n_determinants)
        self.dtype = np.dtype(float)
        self.rectangle_shape = (space.alpha.n_strings, space.beta.n_strings)
        if 32 * space.n_full_determinants > max_workspace_bytes:
            raise MemoryError('MOC full coefficient rectangle exceeds workspace limit')
        self._addresses = None if space.M is None else np.asarray(space.addresses, dtype=np.intp)
        self._cache = {}
        self.cached_bytes = 0
        self._diagonal = None
        self.H_alpha = _string_hamiltonian(space.alpha, space.alpha_orbitals, self.engine)
        self.H_beta = _string_hamiltonian(space.beta, space.beta_orbitals, self.engine)
        self._alpha = _Links(space.alpha)
        self._beta = _Links(space.beta)
        ap, bp = self._alpha.pairs, self._beta.pairs
        if 8 * len(ap) * len(bp) > max_integral_bytes:
            raise MemoryError('MOC mixed orbital-pair integrals exceed limit')
        self.mixed_integrals = np.zeros((len(ap), len(bp)))
        ag, bg = space.alpha_orbitals, space.beta_orbitals
        am, bm = space.alpha.m_values, space.beta.m_values
        # Loop beta pairs outside to reuse Poisson potentials. Only total M
        # is conserved; alpha and beta magnetic numbers may change separately.
        for j, (r, s) in enumerate(bp):
            for i, (p, q) in enumerate(ap):
                if am[p] - am[q] + bm[r] - bm[s] == 0:
                    self.mixed_integrals[i, j] = self.engine.two(ag[p], bg[r], ag[q], bg[s])
        self.mixed_integrals.setflags(write=False)
        self._active = np.flatnonzero(np.any(self.mixed_integrals != 0, axis=1))

    def _G(self, i):
        i = int(i)
        if i in self._cache:
            return self._cache[i]
        G = self._beta.contract(self.mixed_integrals[i])
        size = G.data.nbytes + G.indices.nbytes + G.indptr.nbytes
        if self.cached_bytes + size <= self.cache_bytes:
            self._cache[i] = G
            self.cached_bytes += size
        return G

    def _project(self, C):
        flat = C.ravel()
        return flat if self._addresses is None else flat[self._addresses]

    def matvec(self, c):
        """Return sigma = H c; no integral calls after initialization."""
        c = np.asarray(c)
        if c.shape != (self.shape[0],):
            raise ValueError('expected a flat CI coefficient vector in local order')
        if np.iscomplexobj(c):
            raise TypeError('MOC currently supports real CI vectors only')
        c = np.asarray(c, dtype=float)
        if self._addresses is None:
            C = c.reshape(self.rectangle_shape)
        else:
            C = np.zeros(self.rectangle_shape)
            C.ravel()[self._addresses] = c
        sigma = self.H_alpha @ C + (self.H_beta @ C.T).T
        # (11.8.41)-(11.8.43): gather only nonzero alpha rows, contract
        # with sparse G_beta, then scatter. For fixed pq, destinations
        # are unique, so ordinary indexed += is correct (no np.add.at).
        for i in self._active:
            src, dst, sign = self._alpha.groups[i]
            D = C[src, :] * sign[:, None]
            sigma[dst, :] += (self._G(i) @ D.T).T
        return self._project(sigma)

    __call__ = matvec

    def diagonal(self):
        """Return H_II in local order, using only string/pair intermediates."""
        if self._diagonal is None:
            d = self.H_alpha.diagonal()[:, None] + self.H_beta.diagonal()[None, :]
            for i in self._active:
                p, q = self._alpha.pairs[i]
                if p == q:
                    _, dst, _ = self._alpha.groups[i]
                    d[dst, :] += self._G(i).diagonal()[None, :]
            self._diagonal = self._project(d)
        return self._diagonal.copy()

    def aslinearoperator(self):
        return LinearOperator(self.shape, matvec=lambda x: self.matvec(x.reshape(-1)),
                              rmatvec=lambda x: self.matvec(x.reshape(-1)), dtype=self.dtype)
