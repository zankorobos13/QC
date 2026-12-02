"""Translate magnetic-sector populations into explicit SCF configurations."""
from collections import Counter
from itertools import combinations_with_replacement, product, islice
from numbers import Integral
from scf.system import Configuration


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f'{name} must be an integer')
    return int(value)


def magnetic_sectors(m_values, parity_by_m=None):
    """Unspecified z parity permits both even and odd sectors."""
    ms = tuple(dict.fromkeys(_integer(m, 'm') for m in m_values))
    if not ms:
        raise ValueError('m_values cannot be empty')
    restrictions = {} if parity_by_m is None else dict(parity_by_m)
    if any(m not in ms for m in restrictions):
        raise ValueError('parity_by_m contains a sector outside m_values')
    sectors = []
    for m in ms:
        parity = restrictions.get(m)
        if parity is None:
            parities = (1, -1)
        elif parity in ('even', 1) and not isinstance(parity, bool):
            parities = (1,)
        elif parity in ('odd', -1) and not isinstance(parity, bool):
            parities = (-1,)
        else:
            raise ValueError('parity must be even, odd, +1 or -1')
        sectors.extend((m, p) for p in parities)
    return tuple(sectors)


def _fixed_counts(counts, n, ms):
    if counts is None:
        return None
    result = {}
    for m, count in counts.items():
        m = _integer(m, 'occupation m')
        count = _integer(count, 'occupation count')
        if m not in ms or count < 0:
            raise ValueError('invalid occupation: m outside pool or negative count')
        if count:
            result[m] = count
    if sum(result.values()) != n:
        raise ValueError('occupation counts must equal the number of electrons of that spin')
    return result


def _labels(populations):
    return tuple((m, p, root) for (m, p), count in populations.items()
                 for root in range(count))


def _spin_labels(n, sectors, fixed_counts):
    """Generate one lowest-root configuration per sector population."""
    if fixed_counts is None:
        for occupied in combinations_with_replacement(sectors, n):
            yield _labels(Counter(occupied))
        return
    groups = []
    for m, count in fixed_counts.items():
        allowed = tuple(s for s in sectors if s[0] == m)
        groups.append(tuple(combinations_with_replacement(allowed, count)))
    for assignment in product(*groups):
        yield _labels(Counter(s for group in assignment for s in group))


def occupation_candidates(system, sectors, occupations_alpha=None,
                          occupations_beta=None, max_candidates=1000):
    """Enumerate populations, refusing oversized searches before any SCF."""
    limit = _integer(max_candidates, 'max_candidates')
    if limit < 1:
        raise ValueError('max_candidates must be positive')
    ms = {m for m, _ in sectors}
    alpha = _fixed_counts(occupations_alpha, system.n_alpha, ms)
    beta = _fixed_counts(occupations_beta, system.n_beta, ms)
    def candidates():
        for a in _spin_labels(system.n_alpha, sectors, alpha):
            for b in _spin_labels(system.n_beta, sectors, beta):
                yield Configuration(a, b)
    result = list(islice(candidates(), limit + 1))
    if len(result) > limit:
        raise ValueError('candidate limit exceeded; restrict m_values or occupations')
    return result
