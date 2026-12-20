"""Minimal operation count (MOC) contraction on nonrectangular SCI support.

Adaptation of the spin-string factorization in ci.sigma.moc (Helgaker,
Jorgensen, Olsen, Sec. 11.8.4). Store only the occupied cells of C. For a
link q -> p between alpha rows, only the beta columns of the source and
destination rows are needed for the corresponding G_beta[p,q] subblock.
"""
from collections import defaultdict
from itertools import combinations, islice, product

import numpy as np

from ci.excitation import annihilate, excite, excite_double
from ci.sigma._projected import ProjectedOperator
from ci.sigma.selected import real_vector
from ci.space import SCISpace, occupied_indices


def _links(dst, src, orbitals):
    """Nonzero <dst|E_pq|src> for two active strings of one spin."""
    if dst == src:
        for i in occupied_indices(src):
            yield orbitals[i], orbitals[i], 1
    elif (dst ^ src).bit_count() == 2:
        i = (dst & ~src).bit_length() - 1
        j = (src & ~dst).bit_length() - 1
        yield orbitals[i], orbitals[j], excite(src, i, j)[1]


def _same_spin(active, orbitals, engine):
    """Apply each spin-string H element to all selected spectator cells."""
    for (src, left), (dst, right) in combinations(active.items(), 2):
        diff = (src ^ dst).bit_count()
        if diff > 4:
            continue
        spectators = left.keys() & right.keys()
        if not spectators:
            continue
        if diff == 2:
            p, q, phase = next(_links(dst, src, orbitals))
            value = engine.one(p, q)
            for k in occupied_indices(src & dst):
                t = orbitals[k]
                value += engine.antisym(p, t, q, t)
        else:
            p, q = occupied_indices(dst & ~src)
            r, s = occupied_indices(src & ~dst)
            phase = excite_double(src, p, q, r, s)[1]
            value = engine.antisym(orbitals[p], orbitals[q], orbitals[r], orbitals[s])
        if value:
            for other in spectators:
                yield right[other], left[other], phase * value


def _alpha_groups(rows, orbitals):
    """Active E_alpha[p,q] links grouped by (p,q), including p=q.

    Join strings on their common spectator electrons. Process one q at a
    time rather than keeping all pairs of active strings in memory.
    """
    sources, destinations = defaultdict(list), defaultdict(list)
    for mask, row in rows.items():
        for q in occupied_indices(mask):
            rest, sign = annihilate(mask, q)
            sources[q].append((rest, sign, row))
            destinations[rest].append((q, sign, row))
    for q, links in sources.items():
        by_p = defaultdict(list)
        for rest, s, src in links:
            for p, t, dst in destinations[rest]:
                if p >= q:  # apply the conjugate link by transposition
                    by_p[p].append((src, dst, s*t))
        for p, pairs in by_p.items():
            yield orbitals[p], orbitals[q], pairs


def _mixed(rows, alpha, beta, engine):
    """Project E_alpha[p,q] C G_beta[p,q]^T, including number operators.

    The intermediate (destination alpha, source beta) need not be selected
    and need not have the requested M. Project only after BOTH operations.
    Mixed <pr||qs> equals <pr|qs> because p,q are alpha and r,s beta.
    """
    for p, q, links in _alpha_groups(rows, alpha):
        # Reuse G_beta[p,q] entries across different alpha strings. Its
        # row/column masks refer to active beta strings, not determinants.
        g_beta = {}
        for src, dst, sign in links:
            cells = (combinations(src.items(), 2) if p == q
                     else product(src.items(), dst.items()))
            for (u, j), (v, i) in cells:
                if (u ^ v).bit_count() > 2:
                    continue
                g = g_beta.get((v, u))
                if g is None:
                    g = sum(phase * engine.antisym(p, r, q, s)
                            for r, s, phase in _links(v, u, beta))
                    if len(links) > 1 and len(g_beta) < 8192:
                        g_beta[v, u] = g
                if g:
                    yield i, j, sign * g


class SelectedMOC(ProjectedOperator):
    """Selected spin-string contraction, without a Cartesian CI workspace.

    Pack the gather/scatter operations of each term separately. Multiple
    links between two cells are additive. Cache the packs if they fit,
    otherwise stream the same operations in bounded batches.
    """

    _batch = 8192

    def __init__(self, space: SCISpace, engine=None, *, cache_bytes=64 * 1024**2):
        if not isinstance(space, SCISpace):
            raise TypeError('SelectedMOC requires SCISpace')
        super().__init__(space, engine, cache_bytes)
        self._rows, self._cols = defaultdict(dict), defaultdict(dict)
        for i, (a, b) in enumerate(space):
            self._rows[a][b] = i
            self._cols[b][a] = i
        self._cache = []
        if self.cache_bytes:
            for pack in self._packs():
                size = sum(x.nbytes for x in pack)
                if self.cached_bytes + size > self.cache_bytes:
                    self._cache = None
                    self.cached_bytes = 0
                    break
                self._cache.append(pack)
                self.cached_bytes += size
        else:
            self._cache = None

    def _packs(self):
        a, b = self.space.alpha_orbitals, self.space.beta_orbitals
        terms = [_same_spin(self._rows, a, self.engine),
                 _same_spin(self._cols, b, self.engine)]
        if self.space.n_alpha and self.space.n_beta:
            terms.append(_mixed(self._rows, a, b, self.engine))
        for term in terms:
            while batch := list(islice(term, self._batch)):
                i, j, values = zip(*batch)
                yield np.asarray(i, np.intp), np.asarray(j, np.intp), np.asarray(values, float)

    def matvec(self, c):
        c = real_vector(c, self.shape[0])
        out = self._diag * c
        packs = self._packs() if self._cache is None else self._cache
        for i, j, g in packs:
            np.add.at(out, i, g * c[j])
            np.add.at(out, j, g * c[i])
        return out

    __call__ = matvec
