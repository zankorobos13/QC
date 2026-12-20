"""Harrison--Zarrabian projection for FCI and arbitrary selected determinants.

R. J. Harrison and S. Zarrabian, Chem. Phys. Lett. 158, 393 (1989),
doi:10.1016/0009-2614(89)87358-0. Here the projection is restricted to the
incidences of the supplied space, with real UHF spin-orbital integrals.
"""
from collections import defaultdict
from itertools import combinations

import numpy as np

from ci.sigma._projected import ProjectedOperator
from ci.sigma.selected import real_vector
from ci.space import CISpace


def _projections(space, width):
    """Group signed removals by residual determinant and removed total m.

    Occupied tuples use canonical alpha-then-beta order, even when the
    integral indices are interleaved. Residues are NOT filtered by space.M.
    """
    single = defaultdict(list)
    double = defaultdict(list)
    m = space.basis.m_values
    for k, det in enumerate(space):
        occ = space.occupied(*det)
        for i, p in enumerate(occ):
            rest = occ[:i] + occ[i+1:]
            single[rest, m[p]].append((k, (p,), (-1)**i))
        for i, j in combinations(range(len(occ)), 2):
            # a_q a_p removes position i, then the shifted position j-1.
            p, q = occ[i], occ[j]
            rest = occ[:i] + occ[i+1:j] + occ[j+1:]
            double[rest, m[p] + m[q]].append((k, (p, q), (-1)**(i+j-1)))
    # Batch residuals with equal numbers of incidences. Different groups
    # may contain the same determinant, so scatter must be additive.
    for groups in (single, double):
        batches = defaultdict(list)
        for entries in groups.values():
            if len(entries) > 1:  # singletons only contribute to the diagonal
                batches[len(entries)].append(entries)
        for size, entries in batches.items():
            step = max(1, width**2 // size**2)
            for start in range(0, len(entries), step):
                block = entries[start:start+step]
                indices, labels, signs = zip(*(zip(*row) for row in block))
                yield np.asarray(indices, dtype=np.intp), labels, np.asarray(signs, float)


class HZ(ProjectedOperator):
    """Apply h via N-1 and <pq||rs> via N-2 intermediates.

    Each pair occurs in canonical order only once, hence no factor 1/2 or
    1/4. Use the Davidson diagonal separately. A large residue (including
    the vacuum for two electrons) is contracted in bounded tiles. Only
    integral tiles count towards cache_bytes, not the incidence lists.
    """

    _tile_size = 128

    def __init__(self, space: CISpace, engine=None, *, cache_bytes=64 * 1024**2):
        if not isinstance(space, CISpace):
            raise TypeError('HZ requires a CI space')
        super().__init__(space, engine, cache_bytes)
        self._groups = tuple(_projections(space, self._tile_size))
        self._cache = {}

    def _tile(self, key, labels, a, b):
        if key in self._cache:
            return self._cache[key]
        integral = self.engine.one if len(labels[0][0]) == 1 else self.engine.antisym
        block = np.zeros((len(labels), a.stop - a.start, b.stop - b.start))
        for k, pairs in enumerate(labels):
            for i, bra in enumerate(pairs[a]):
                for j in range(i + 1 if a == b else 0, block.shape[2]):
                    block[k, i, j] = integral(*bra, *pairs[b.start + j])
                    if a == b:
                        block[k, j, i] = block[k, i, j]
        if self.cached_bytes + block.nbytes <= self.cache_bytes:
            self._cache[key] = block
            self.cached_bytes += block.nbytes
        return block

    def matvec(self, c):
        c = real_vector(c, self.shape[0])
        out = self._diag * c
        width = self._tile_size
        for group, (idx, labels, signs) in enumerate(self._groups):
            d = signs * c[idx]
            e = np.zeros_like(d)
            n = idx.shape[1]
            for i in range(0, n, width):
                a = slice(i, min(i + width, n))
                for j in range(i, n, width):
                    b = slice(j, min(j + width, n))
                    block = self._tile((group, i, j), labels, a, b)
                    e[:, a] += np.einsum('lij,lj->li', block, d[:, b])
                    if i != j:
                        e[:, b] += np.einsum('lij,li->lj', block, d[:, a])
            np.add.at(out, idx, signs * e)
        return out

    __call__ = matvec
