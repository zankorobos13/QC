"""Deterministic accumulation and ranking of single/double substitutions."""
from heapq import nsmallest
from math import isfinite

import numpy as np

from ci.excitation import determinant_excitations
from ci.sigma.selected import real_vector
from ci.slater_condon import SlaterCondon
from ci.space import SCISpace


def accumulate_external(space: SCISpace, coefficients, engine, *, sources=None,
                        bucket=0, buckets=1):
    """Accumulate signed H_AI c_I for A outside V, optionally from a core.

    Buckets partition targets, never sources. The same key follows every
    contribution to A. Python int masks can be arbitrarily wide.
    """
    if not isinstance(space, SCISpace):
        raise TypeError('expected SCISpace')
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (bucket, buckets)) or not 0 <= bucket < buckets:
        raise ValueError('invalid bucket index or count')
    c = real_vector(coefficients, space.n_determinants)
    indices = range(len(c)) if sources is None else tuple(sources)
    if sources is not None and len(set(indices)) != len(indices):
        raise ValueError('duplicate source')
    sc = SlaterCondon(space, engine)
    internal = set(space)
    v = {}
    for i in indices:
        ket = space.determinant(i)
        if c[i] == 0:
            continue
        for exc in determinant_excitations(space, *ket):
            a = exc.target
            if a in internal or (buckets > 1 and hash(a) % buckets != bucket):
                continue
            h = sc.element_from_excitation(ket, exc)
            if h:
                v[a] = v.get(a, 0.) + h * float(c[i])
    return v


def en_terms(space, engine, energy, couplings, min_gap):
    """Yield (determinant, coupling, gap, amplitude) with signed EN gap."""
    if not isfinite(energy) or not isfinite(min_gap) or min_gap <= 0:
        raise ValueError('require finite energy and positive finite min_gap')
    sc = SlaterCondon(space, engine)
    for det, v in couplings.items():
        if v == 0:
            continue
        gap = energy - sc.diagonal(det)
        if not isfinite(gap) or not isfinite(v):
            raise ValueError(f'non-finite external term at {det}')
        if abs(gap) < min_gap:
            raise ArithmeticError(f'EN intruder {det}: gap={gap:g}, coupling={v:g}. '
                                  'Include this determinant in the seed.')
        yield det, v, gap, v / gap


def select(space, engine, energy, c, *, method, target_dets, core_dets, n_add,
           min_gap, buckets=1):
    """Propose a new V. ASCI uses |c| for core members, |t| elsewhere.

    Only search is core-truncated. Nested mode grows V by largest absolute
    EN energy contributions. Lexicographic mask order resolves exact ties.
    """
    dets = list(space)
    c = real_vector(c, len(dets))
    if method == 'asci':
        sources = nsmallest(core_dets, range(len(c)), key=lambda i: (-abs(c[i]), dets[i]))
        # Tubman et al. (2016), Eq. 4 and steps 1-2: non-core members
        # compete on the same footing as newly generated determinants.
        ranking = [(-abs(c[i]), dets[i]) for i in sources]
        space = space.with_determinants(dets[i] for i in sources)
        c = c[sources]
        limit = target_dets
    elif method == 'nested':
        ranking = []
        limit = min(n_add, target_dets - len(dets))
        if limit <= 0:
            return dets
    else:
        raise ValueError('method must be asci or nested')
    for b in range(buckets):
        v = accumulate_external(space, c, engine, bucket=b, buckets=buckets)
        for a, va, gap, t in en_terms(space, engine, energy, v, min_gap):
            score = abs(t) if method == 'asci' else abs(va * t)
            ranking.append((-score, a))
        ranking = nsmallest(limit, ranking)
        del v
    chosen = [a for _, a in ranking]
    return chosen if method == 'asci' else dets + chosen


def transfer(space, coefficients, new_space):
    """Reindex by occupation masks, including permutations and deletions."""
    if space.basis is not new_space.basis:
        raise ValueError('warm start requires identical orbital basis')
    old = dict(zip(space, real_vector(coefficients, space.n_determinants)))
    return np.array([old.get(d, 0.) for d in new_space])
