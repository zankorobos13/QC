"""Fermion operations and string links for FCI and selected CI.

All masks are Python ints, bit p is spin-local orbital p (zero based).
The determinant convention is the same as ci.space: all alpha creation
operators precede all beta creation operators, each in increasing local
orbital order. Integral indices in determinant-level records are global
OrbitalBasis indices, NOT necessarily numerically sorted.

Operator convention (operators act from right to left):
    single: a_p^+ a_q
    double: a_p^+ a_q^+ a_s a_r

The link table includes diagonal number operators and uses global Olsen
addresses for destinations, not compact SCI or fixed-M determinant indices.
No integral evaluation or CI coefficient storage takes place here.
"""
from itertools import combinations
from numbers import Integral
from typing import Iterator, NamedTuple

import numpy as np

from ci.space import CISpace, Determinant, StringSpace, occupied_indices


class SingleExcitation(NamedTuple):
    p: int      # created orbital
    q: int      # annihilated orbital
    target: int
    sign: int


class DoubleExcitation(NamedTuple):
    p: int      # created orbitals p < q
    q: int
    r: int      # annihilated orbitals r < s
    s: int
    target: int
    sign: int


class DeterminantExcitation(NamedTuple):
    target: Determinant
    holes: tuple[int, ...]      # global basis indices in canonical order
    particles: tuple[int, ...]  # global basis indices in canonical order
    sign: int

    @property
    def degree(self) -> int:
        return len(self.holes)


# Column indices in build_link_table().
LINK_P, LINK_Q, LINK_ADDRESS, LINK_SIGN = range(4)


def _nonnegative_int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f'{name} must be an integer')
    value = int(value)
    if value < 0:
        raise ValueError(f'{name} must be nonnegative')
    return value


def _phase(string: int, p: int) -> int:
    return 1 - 2 * ((string & ((1 << p) - 1)).bit_count() & 1)


def _annihilate(string: int, p: int) -> tuple[int, int] | None:
    bit = 1 << p
    if not string & bit:
        return None
    return string ^ bit, _phase(string, p)


def _create(string: int, p: int) -> tuple[int, int] | None:
    bit = 1 << p
    if string & bit:
        return None
    return string | bit, _phase(string, p)


def annihilate(string: int, p: int) -> tuple[int, int] | None:
    """Apply a_p; return (new_mask, sign), or None for a zero result."""
    return _annihilate(_nonnegative_int(string, 'string'),
                       _nonnegative_int(p, 'orbital'))


def create(string: int, p: int) -> tuple[int, int] | None:
    """Apply a_p^+; return (new_mask, sign), or None for a zero result."""
    return _create(_nonnegative_int(string, 'string'),
                   _nonnegative_int(p, 'orbital'))


def _excite(string: int, p: int, q: int) -> tuple[int, int] | None:
    first = _annihilate(string, q)
    if first is None:
        return None
    second = _create(first[0], p)
    if second is None:
        return None
    return second[0], first[1] * second[1]


def excite(string: int, p: int, q: int) -> tuple[int, int] | None:
    """Apply a_p^+ a_q, including p == q (the number operator)."""
    return _excite(_nonnegative_int(string, 'string'),
                   _nonnegative_int(p, 'p'), _nonnegative_int(q, 'q'))


def _apply_excitation(string: int, holes: tuple[int, ...],
                      particles: tuple[int, ...]) -> tuple[int, int] | None:
    """Apply ordered holes, then reversed particles; inputs already validated."""
    sign = 1
    for r in holes:
        result = _annihilate(string, r)
        if result is None:
            return None
        string, phase = result
        sign *= phase
    for p in reversed(particles):
        result = _create(string, p)
        if result is None:
            return None
        string, phase = result
        sign *= phase
    return string, sign


def excite_double(string: int, p: int, q: int, r: int, s: int) -> tuple[int, int] | None:
    """Apply a_p^+ a_q^+ a_s a_r, with the supplied operator order."""
    string = _nonnegative_int(string, 'string')
    p, q, r, s = (_nonnegative_int(i, 'orbital') for i in (p, q, r, s))
    return _apply_excitation(string, (r, s), (p, q))


def _string_degree(source: int, target: int) -> int:
    source = _nonnegative_int(source, 'source')
    target = _nonnegative_int(target, 'target')
    if source.bit_count() != target.bit_count():
        raise ValueError('strings must have the same electron count')
    return (source ^ target).bit_count() // 2


def excitation_degree(source: int | Determinant, target: int | Determinant) -> int:
    """Number of substituted electrons, for strings or determinant pairs."""
    if isinstance(source, tuple) and isinstance(target, tuple):
        if len(source) != 2 or len(target) != 2:
            raise ValueError('a determinant must contain two spin strings')
        return sum(_string_degree(a, b) for a, b in zip(source, target))
    if isinstance(source, tuple) or isinstance(target, tuple):
        raise TypeError('source and target must both be strings or determinants')
    return _string_degree(source, target)


def _occupied_virtual(string: int, n_orbitals: int):
    string = _nonnegative_int(string, 'string')
    n_orbitals = _nonnegative_int(n_orbitals, 'n_orbitals')
    if string.bit_length() > n_orbitals:
        raise ValueError('occupation string outside orbital space')
    occupied = tuple(occupied_indices(string))
    virtual = tuple(occupied_indices(((1 << n_orbitals) - 1) ^ string))
    return string, occupied, virtual


def single_excitations(string: int, n_orbitals: int) -> Iterator[SingleExcitation]:
    """Generate every unique substitution q -> p (no diagonal links)."""
    string, occupied, virtual = _occupied_virtual(string, n_orbitals)
    for q in occupied:
        for p in virtual:
            target, sign = _excite(string, p, q)
            yield SingleExcitation(p, q, target, sign)


def double_excitations(string: int, n_orbitals: int) -> Iterator[DoubleExcitation]:
    """Generate every unique same-spin double, p < q and r < s."""
    string, occupied, virtual = _occupied_virtual(string, n_orbitals)
    for r, s in combinations(occupied, 2):
        for p, q in combinations(virtual, 2):
            target, sign = _apply_excitation(string, (r, s), (p, q))
            yield DoubleExcitation(p, q, r, s, target, sign)


def excitation_between(space: CISpace, source: Determinant,
                       target: Determinant) -> DeterminantExcitation:
    """Determine substitutions and phase for an arbitrary determinant pair.

    If holes=(r1,...,rk), particles=(p1,...,pk), the phase is that of
    a_p1^+ ... a_pk^+ a_rk ... a_r1 |source> = sign |target>.
    Indices are in canonical alpha-then-beta order, mapped to the integral
    basis. Both determinants may be outside the selected CI space.
    This is purely fermionic algebra: no M/parity selection is applied.
    """
    a, b = source
    c, d = target
    a, b = space.alpha.validate(a), space.beta.validate(b)
    c, d = space.alpha.validate(c), space.beta.validate(d)
    na = space.n_orbitals_alpha
    source_mask, target_mask = a | (b << na), c | (d << na)
    holes = tuple(occupied_indices(source_mask & ~target_mask))
    particles = tuple(occupied_indices(target_mask & ~source_mask))
    _, sign = _apply_excitation(source_mask, holes, particles)
    orbitals = space.alpha_orbitals + space.beta_orbitals
    return DeterminantExcitation((c, d), tuple(orbitals[i] for i in holes),
                                 tuple(orbitals[i] for i in particles), sign)


def determinant_excitations(space: CISpace, alpha: int, beta: int, *,
                            internal_only: bool = False,
                            conserve_m: bool = True) -> Iterator[DeterminantExcitation]:
    """Generate unique single and double determinant substitutions.

    Includes alpha, beta, alpha-alpha, beta-beta and alpha-beta excitations.
    By default, retain only total-M-conserving transitions (even for M=None).
    Set conserve_m=False for purely combinatorial generation in M=None.
    A fixed-M space always enforces its sector. Z parity is not filtered.
    internal_only=True restricts targets to stored determinants; False also
    allows external SCI determinants, useful for selection and PT2.
    The source need not be selected, but must have the correct spin counts
    and belong to the requested M sector, if any.
    """
    a, b = space.alpha.validate(alpha), space.beta.validate(beta)
    am, bm = space.alpha.m_values, space.beta.m_values
    ag, bg = space.alpha_orbitals, space.beta_orbitals
    if space.M is not None and space.magnetic_number(a, b) != space.M:
        raise ValueError('source determinant is outside the fixed-M sector')
    conserve = conserve_m or space.M is not None

    def allowed(target, delta_m):
        return ((not conserve or delta_m == 0)
                and (not internal_only or space.contains(*target)))

    # Keep ALL spin-string singles: individual M_alpha and M_beta may
    # change in a mixed double even though their sum must be conserved.
    alpha_singles = tuple(single_excitations(a, len(ag)))
    beta_singles = tuple(single_excitations(b, len(bg)))
    for p, q, t, sign in alpha_singles:
        target = (t, b)
        if allowed(target, am[p] - am[q]):
            yield DeterminantExcitation(target, (ag[q],), (ag[p],), sign)
    for p, q, t, sign in beta_singles:
        target = (a, t)
        if allowed(target, bm[p] - bm[q]):
            yield DeterminantExcitation(target, (bg[q],), (bg[p],), sign)
    for p, q, r, s, t, sign in double_excitations(a, len(ag)):
        target = (t, b)
        if allowed(target, am[p] + am[q] - am[r] - am[s]):
            yield DeterminantExcitation(target, (ag[r], ag[s]), (ag[p], ag[q]), sign)
    for p, q, r, s, t, sign in double_excitations(b, len(bg)):
        target = (a, t)
        if allowed(target, bm[p] + bm[q] - bm[r] - bm[s]):
            yield DeterminantExcitation(target, (bg[r], bg[s]), (bg[p], bg[q]), sign)
    for p, r, ta, sa in alpha_singles:
        for q, s, tb, sb in beta_singles:
            target = (ta, tb)
            if allowed(target, am[p] - am[r] + bm[q] - bm[s]):
                yield DeterminantExcitation(target, (ag[r], bg[s]),
                                             (ag[p], bg[q]), sa * sb)


def build_link_table(space: StringSpace, *, include_diagonal: bool = True) -> np.ndarray:
    """Build the string-based table of all E_pq = a_p^+ a_q transitions.

    table[i, k] = (p, q, target_Olsen_address, sign).
    Row i is the local index of a stored source string. In full StringSpace,
    i is also its Olsen address; in SCI it need not be. Destinations include
    non-selected strings, and no individual magnetic-number filter is used.
    For SCI, resolve a destination with space.index_from_address() if needed.

    Shape: (n_strings, n_electrons*(n_orbitals-n_electrons) + n_electrons, 4)
    when include_diagonal=True. Diagonal links come first, then singles.
    The table is read-only and uses int32 or int64; Python-int addresses that
    exceed int64 are supported by StringSpace, but not by this dense table.
    """
    n, k = space.n_electrons, space.n_orbitals
    n_links = n * (k - n) + (n if include_diagonal else 0)
    max_value = max(k - 1, space.n_full_strings - 1)
    if max_value > np.iinfo(np.int64).max:
        raise OverflowError('Olsen addresses exceed int64 link-table capacity')
    dtype = np.int32 if max_value <= np.iinfo(np.int32).max else np.int64
    table = np.empty((space.n_strings, n_links, 4), dtype=dtype)
    for i, string in enumerate(space.strings):
        j = 0
        if include_diagonal:
            address = space.addresses[i]
            for q in occupied_indices(string):
                table[i, j] = (q, q, address, 1)
                j += 1
        for p, q, target, sign in single_excitations(string, k):
            table[i, j] = (p, q, space.address(target), sign)
            j += 1
    table.setflags(write=False)
    return table
