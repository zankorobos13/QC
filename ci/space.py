"""Determinant spaces for FCI and selected CI in a fixed spin-orbital basis.

A string is a nonnegative Python int; bit p denotes spin-local orbital p.
A determinant is (alpha_mask, beta_mask). The canonical fermion order is
alpha then beta, preserving the original basis order within each spin.

Addresses are zero-based, lexicographic in occupied orbital indices (PDF example); they do not depend on
selection or magnetic symmetry. Local indices describe the actual CI vector.
FCI uses rectangular magnetic blocks; SCI stores only selected pairs.
Both support an optional fixed total orbital M. Z parity is not fixed.
"""
from abc import ABC, abstractmethod
from bisect import bisect_right
from dataclasses import dataclass
from math import comb
from itertools import combinations
from numbers import Integral
from types import MappingProxyType
from typing import Iterable, Iterator

import numpy as np

from orbitals.basis import OrbitalBasis

Determinant = tuple[int, int]


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f'{name} must be an integer')
    return int(value)


def _checked_index(index, size, name='index'):
    index = _integer(index, name)
    if not 0 <= index < size:
        raise IndexError(f'{name} out of range: {index}')
    return index


def occupied_indices(string: int) -> Iterator[int]:
    """Yield occupied spin-local orbitals in increasing order."""
    string = _integer(string, 'string')
    if string < 0:
        raise ValueError('negative occupation string')
    while string:
        bit = string & -string
        yield bit.bit_length() - 1
        string ^= bit


def _all_strings(k, n):
    """Masks in lexicographic order of occupied orbital tuples."""
    for occ in combinations(range(k), n):
        yield sum(1 << p for p in occ)


class StringSpace:
    """Full combinatorial addressing, with optionally selected stored strings.

    n_strings is the number of stored unique strings; n_full_strings is
    the cardinality of the underlying unrestricted combinatorial space.
    strings and addresses have the same ordering (ascending global address).
    """

    def __init__(self, m_values: Iterable[int], n_electrons: int, *,
                 strings: Iterable[int] | None = None):
        self.m_values = tuple(_integer(m, 'm') for m in m_values)
        self.n_orbitals = len(self.m_values)
        self.n_electrons = _integer(n_electrons, 'n_electrons')
        k, n = self.n_orbitals, self.n_electrons
        if not 0 <= n <= k:
            raise ValueError('electron count outside orbital space')
        self.n_full_strings = comb(k, n)
        # Pascal weights W[p,j] = C(p,j); Python ints avoid overflow.
        self.binomial = tuple(tuple(comb(p, j) if j <= p else 0
                                    for j in range(n + 1))
                              for p in range(k + 1))
        self.is_full = strings is None
        if self.is_full:
            self.strings = tuple(_all_strings(k, n))
            self.addresses = range(self.n_full_strings)
            self.address_to_index = None  # address == index
        else:
            self.strings = tuple(sorted({self.validate(s) for s in strings}, key=self.address))
            self.addresses = tuple(self.address(s) for s in self.strings)
            self.address_to_index = MappingProxyType({a: i for i, a in enumerate(self.addresses)})
        self.n_strings = len(self.strings)
        self.string_m = tuple(self.magnetic_number(s) for s in self.strings)
        groups = {}
        positions = [0] * self.n_strings
        for i, m in enumerate(self.string_m):
            group = groups.setdefault(m, [])
            positions[i] = len(group)
            group.append(i)
        self.groups = MappingProxyType({m: tuple(groups[m]) for m in sorted(groups)})
        self.group_positions = tuple(positions)

    def validate(self, string: int) -> int:
        string = _integer(string, 'string')
        if string < 0 or string.bit_length() > self.n_orbitals:
            raise ValueError('occupation string outside orbital space')
        if string.bit_count() != self.n_electrons:
            raise ValueError('wrong electron count in occupation string')
        return string

    def address(self, string: int) -> int:
        """Zero-based rank in the explicit PDF example order."""
        string = self.validate(string)
        k, n = self.n_orbitals, self.n_electrons
        # Hockey-stick identity: count all preceding occupied tuples.
        return self.n_full_strings - 1 - sum(
            self.binomial[k - 1 - p][n - j + 1]
            for j, p in enumerate(occupied_indices(string), 1))

    def string(self, address: int) -> int:
        """Inverse lexicographic rank, including non-selected strings."""
        address = _checked_index(address, self.n_full_strings, 'string address')
        if self.is_full:
            return self.strings[address]
        # Reverse the orbital labels and complement the colex rank.
        address = self.n_full_strings - 1 - address
        mask = 0
        upper = self.n_orbitals - 1
        for j in range(self.n_electrons, 0, -1):
            lo, hi = j - 1, upper
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self.binomial[mid][j] <= address:
                    lo = mid
                else:
                    hi = mid - 1
            mask |= 1 << (self.n_orbitals - 1 - lo)
            address -= self.binomial[lo][j]
            upper = lo - 1
        return mask

    def index_from_address(self, address: int) -> int:
        address = _checked_index(address, self.n_full_strings, 'string address')
        if self.is_full:
            return address
        return self.address_to_index[address]

    def index(self, string: int) -> int:
        """Local index of a stored string; raises KeyError if not stored."""
        return self.index_from_address(self.address(string))

    def string_from_index(self, index: int) -> int:
        return self.strings[_checked_index(index, self.n_strings)]

    def magnetic_number(self, string: int) -> int:
        return sum(self.m_values[p] for p in occupied_indices(self.validate(string)))

    def __iter__(self):
        return iter(self.strings)


class CISpace(ABC):
    """Shared spin partition, addressing and basis mapping; no CI coefficients."""

    def __init__(self, basis: OrbitalBasis, n_alpha=None, n_beta=None, *, M: int | None = None):
        self.basis = basis
        self.M = None if M is None else _integer(M, 'M')
        system = basis.result.system
        self.n_alpha = _integer(system.n_alpha if n_alpha is None else n_alpha, 'n_alpha')
        self.n_beta = _integer(system.n_beta if n_beta is None else n_beta, 'n_beta')
        if (self.n_alpha, self.n_beta) != (system.n_alpha, system.n_beta):
            raise ValueError('CI electron counts must match the UHF system')
        spin_values = tuple(_integer(s, 'spin') for s in basis.spin_values)
        m_values = tuple(_integer(m, 'm') for m in basis.m_values)
        if len(spin_values) != basis.n_orbitals or len(m_values) != basis.n_orbitals:
            raise ValueError('inconsistent orbital basis metadata')
        if any(s not in (-1, 1) for s in spin_values):
            raise ValueError('spin must be +1 or -1')
        self.alpha_orbitals = tuple(i for i, s in enumerate(spin_values) if s == 1)
        self.beta_orbitals = tuple(i for i, s in enumerate(spin_values) if s == -1)
        self.n_orbitals_alpha = len(self.alpha_orbitals)
        self.n_orbitals_beta = len(self.beta_orbitals)
        self._m_alpha = tuple(m_values[i] for i in self.alpha_orbitals)
        self._m_beta = tuple(m_values[i] for i in self.beta_orbitals)
        for n, k in ((self.n_alpha, self.n_orbitals_alpha), (self.n_beta, self.n_orbitals_beta)):
            if not 0 <= n <= k:
                raise ValueError('insufficient orbitals for CI electron count')
        self.n_full_determinants = comb(self.n_orbitals_alpha, self.n_alpha) * comb(self.n_orbitals_beta, self.n_beta)

    @property
    def reference(self) -> Determinant:
        """UHF reference masks, even if outside this CI space.

        Use contains(*reference) before requesting a local index.
        """
        return self.from_occupied(self.basis.occupied_indices)

    def from_occupied(self, occupied: Iterable[int]) -> Determinant:
        """Convert global OrbitalBasis indices to spin-local masks."""
        occ = tuple(_checked_index(p, self.basis.n_orbitals, 'orbital index') for p in occupied)
        if len(set(occ)) != len(occ):
            raise ValueError('duplicate occupied orbital')
        occ = set(occ)
        a = sum(1 << p for p, global_p in enumerate(self.alpha_orbitals) if global_p in occ)
        b = sum(1 << p for p, global_p in enumerate(self.beta_orbitals) if global_p in occ)
        return self.alpha.validate(a), self.beta.validate(b)

    def occupied(self, alpha: int, beta: int) -> tuple[int, ...]:
        """Global indices for IntegralEngine, in canonical alpha-then-beta order."""
        a, b = self.alpha.validate(alpha), self.beta.validate(beta)
        return (tuple(self.alpha_orbitals[p] for p in occupied_indices(a))
                + tuple(self.beta_orbitals[p] for p in occupied_indices(b)))

    def address(self, alpha: int, beta: int) -> int:
        """Stable full determinant address, independent of CI storage order."""
        return self.alpha.address(alpha) * self.beta.n_full_strings + self.beta.address(beta)

    def determinant_from_address(self, address: int) -> Determinant:
        address = _checked_index(address, self.n_full_determinants, 'determinant address')
        a, b = divmod(address, self.beta.n_full_strings)
        return self.alpha.string(a), self.beta.string(b)

    def magnetic_number(self, alpha: int, beta: int) -> int:
        return self.alpha.magnetic_number(alpha) + self.beta.magnetic_number(beta)

    @abstractmethod
    def determinant(self, index: int) -> Determinant:
        """Recover a stored determinant from its local CI-vector index."""

    @abstractmethod
    def index(self, alpha: int, beta: int) -> int:
        """Local CI-vector index; KeyError for a valid but absent determinant."""

    def contains(self, alpha: int, beta: int) -> bool:
        try:
            self.index(alpha, beta)
        except (TypeError, ValueError, IndexError, KeyError):
            return False
        return True

    def iter_determinants(self) -> Iterator[Determinant]:
        for i in range(self.n_determinants):
            yield self.determinant(i)

    def __iter__(self):
        return self.iter_determinants()


@dataclass(frozen=True)
class FCIBlock:
    """Rectangular coefficient block; string indices refer to StringSpace."""
    M_alpha: int
    M_beta: int
    alpha_indices: tuple[int, ...]
    beta_indices: tuple[int, ...]
    offset: int

    @property
    def M(self):
        return self.M_alpha + self.M_beta

    @property
    def shape(self):
        return len(self.alpha_indices), len(self.beta_indices)

    @property
    def size(self):
        na, nb = self.shape
        return na * nb

    @property
    def stop(self):
        return self.offset + self.size


class FCISpace(CISpace):
    """All determinants, implicitly stored as rectangular magnetic blocks.

    Local vector order: blocks sorted by (total M, M_alpha, M_beta), then
    row-major within a block. M=None includes all M; otherwise only blocks
    with M_alpha + M_beta == M are stored. Blocks of different total M
    cannot interact; blocks of the same total M can interact. A sector
    absent from the orbital basis has zero determinants.
    """

    def __init__(self, basis: OrbitalBasis, n_alpha=None, n_beta=None, *, M: int | None = None):
        super().__init__(basis, n_alpha, n_beta, M=M)
        self.alpha = StringSpace(self._m_alpha, self.n_alpha)
        self.beta = StringSpace(self._m_beta, self.n_beta)
        if self.M is None:
            keys = sorted(((a, b) for a in self.alpha.groups for b in self.beta.groups),
                          key=lambda key: (sum(key), *key))
        else:
            # Directly match complementary spin-string groups, without
            # enumerating the Cartesian product or individual determinants.
            keys = [(a, self.M - a) for a in self.alpha.groups
                    if self.M - a in self.beta.groups]
        blocks = []
        offset = 0
        by_m = {}
        for a, b in keys:
            block = FCIBlock(a, b, self.alpha.groups[a], self.beta.groups[b], offset)
            blocks.append(block)
            by_m.setdefault(block.M, []).append(block)
            offset = block.stop
        self.blocks = tuple(blocks)
        self.blocks_by_M = MappingProxyType({m: tuple(bs) for m, bs in by_m.items()})
        self._block_by_key = {(b.M_alpha, b.M_beta): b for b in self.blocks}
        self._offsets = tuple(b.offset for b in self.blocks)
        self.n_determinants = offset
        if self.M is None:
            assert offset == self.n_full_determinants

    def determinant(self, index: int) -> Determinant:
        index = _checked_index(index, self.n_determinants)
        block = self.blocks[bisect_right(self._offsets, index) - 1]
        i, j = divmod(index - block.offset, block.shape[1])
        return self.alpha.strings[block.alpha_indices[i]], self.beta.strings[block.beta_indices[j]]

    def index(self, alpha: int, beta: int) -> int:
        i, j = self.alpha.index(alpha), self.beta.index(beta)
        block = self._block_by_key[self.alpha.string_m[i], self.beta.string_m[j]]
        return block.offset + self.alpha.group_positions[i] * block.shape[1] + self.beta.group_positions[j]

    def iter_determinants(self) -> Iterator[Determinant]:
        for block in self.blocks:
            for i in block.alpha_indices:
                a = self.alpha.strings[i]
                for j in block.beta_indices:
                    yield a, self.beta.strings[j]

    def block_view(self, coefficients: np.ndarray, block: FCIBlock) -> np.ndarray:
        """Return a zero-copy rectangular view of a flat, C-contiguous CI vector."""
        if not isinstance(coefficients, np.ndarray) or coefficients.shape != (self.n_determinants,):
            raise ValueError('expected a one-dimensional NumPy CI vector of matching size')
        if not coefficients.flags.c_contiguous:
            raise ValueError('CI vector must be contiguous')
        if self._block_by_key.get((block.M_alpha, block.M_beta)) is not block:
            raise ValueError('block does not belong to this CI space')
        return coefficients[block.offset:block.stop].reshape(block.shape)


class SCISpace(CISpace):
    """Selected determinants stored as pairs of local unique-string indices.

    Local determinant order is input order. Duplicate determinants are rejected
    to avoid ambiguity in coefficient indexing. An empty selection is allowed.
    With fixed M, determinants outside that sector are rejected (not silently
    discarded).
    """

    def __init__(self, basis: OrbitalBasis, n_alpha=None, n_beta=None, *,
                 determinants: Iterable[Determinant], M: int | None = None):
        super().__init__(basis, n_alpha, n_beta, M=M)
        # Validate and deduplicate strings before allocating the final pair array.
        masks = []
        seen = set()
        for a, b in determinants:
            a, b = _integer(a, 'alpha string'), _integer(b, 'beta string')
            for s, n, k in ((a, self.n_alpha, self.n_orbitals_alpha), (b, self.n_beta, self.n_orbitals_beta)):
                if s < 0 or s.bit_length() > k or s.bit_count() != n:
                    raise ValueError('invalid selected determinant occupation')
            if self.M is not None:
                total_m = (sum(self._m_alpha[p] for p in occupied_indices(a))
                           + sum(self._m_beta[p] for p in occupied_indices(b)))
                if total_m != self.M:
                    raise ValueError(f'selected determinant has M={total_m}, expected M={self.M}')
            if (a, b) in seen:
                raise ValueError('duplicate selected determinant')
            seen.add((a, b))
            masks.append((a, b))
        del seen
        self.alpha = StringSpace(self._m_alpha, self.n_alpha, strings=(a for a, _ in masks))
        self.beta = StringSpace(self._m_beta, self.n_beta, strings=(b for _, b in masks))
        self.n_determinants = len(masks)
        max_index = max(self.alpha.n_strings, self.beta.n_strings) - 1
        dtype = np.int32 if max_index <= np.iinfo(np.int32).max else np.int64
        pairs = np.empty((self.n_determinants, 2), dtype=dtype)
        lookup = {}
        for i, (a, b) in enumerate(masks):
            pair = self.alpha.index(a), self.beta.index(b)
            pairs[i] = pair
            lookup[pair] = i
        pairs.setflags(write=False)
        self.determinants = pairs
        self.determinant_to_index = MappingProxyType(lookup)

    def determinant(self, index: int) -> Determinant:
        i, j = self.determinants[_checked_index(index, self.n_determinants)]
        return self.alpha.strings[int(i)], self.beta.strings[int(j)]

    def index(self, alpha: int, beta: int) -> int:
        return self.determinant_to_index[self.alpha.index(alpha), self.beta.index(beta)]

    def with_determinants(self, determinants: Iterable[Determinant]):
        """Build a new selection; old local indices and CI vectors stay valid."""
        return type(self)(self.basis, self.n_alpha, self.n_beta,
                          determinants=determinants, M=self.M)
