"""Deterministic Epstein--Nesbet correction from the complete selected vector."""
from dataclasses import dataclass
from math import fsum, inf, sqrt

import numpy as np

from ci.selection import accumulate_external, en_terms
from ci.sigma.selected import real_vector


@dataclass(frozen=True)
class PT2Result:
    energy_pt2: float
    energy_total: float
    n_external: int  # nonzero couplings after summation
    residual_norm: float
    first_order_norm: float
    min_abs_denominator: float | None
    n_positive_denominators: int


def en_pt2(space, engine, energy, coefficients, *, min_gap=1e-10, buckets=1):
    """Compute sum_A |(H_QV c)_A|^2 / (E - H_AA), without screening.

    The caller supplies a converged eigenpair of H_VV. Near poles with
    nonzero numerator raise. Positive denominators are retained and counted.
    """
    c = real_vector(coefficients, space.n_determinants)
    if abs(np.linalg.norm(c) - 1) > 1e-9:
        raise ValueError('PT2 requires a normalized CI vector')
    if isinstance(buckets, bool) or not isinstance(buckets, int) or buckets < 1:
        raise ValueError('buckets must be a positive integer')
    count = positive = 0
    closest = inf
    v2 = t2 = 0.
    partial = []
    for b in range(buckets):
        v = accumulate_external(space, c, engine, bucket=b, buckets=buckets)
        terms = []
        for _, va, gap, t in en_terms(space, engine, energy, v, min_gap):
            count += 1
            positive += int(gap > 0)
            closest = min(closest, abs(gap))
            v2 += va * va
            t2 += t * t
            terms.append(va * t)
        partial.append(fsum(terms))
        del terms, v
    e2 = fsum(partial)
    return PT2Result(e2, energy + e2, count, sqrt(v2), sqrt(t2),
                     closest if count else None, positive)
