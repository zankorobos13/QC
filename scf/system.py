"""Physical inputs and explicit or shorthand electronic configurations."""

from collections import Counter
from dataclasses import dataclass
from itertools import product
from math import isfinite
from numbers import Integral
from typing import TypeAlias

B0 = 235050.0
OrbitalLabel: TypeAlias = tuple[int, int, int]  # m, z parity, root
Occupation: TypeAlias = int | OrbitalLabel


@dataclass(frozen=True)
class ElectronicSystem:
    Z: float
    n_alpha: int
    n_beta: int
    B: float = 0.0

    def __post_init__(self):
        if (
            not (isfinite(self.Z) and isfinite(self.B))
            or self.Z <= 0
            or self.B < 0
            or not all(isinstance(n, Integral) and not isinstance(n, bool) and n >= 0
                       for n in (self.n_alpha, self.n_beta))
            or self.n_alpha + self.n_beta < 1
        ):
            raise ValueError('invalid system')

    @property
    def n_electrons(self):
        return self.n_alpha + self.n_beta

    @property
    def multiplicity_projection(self):
        return (self.n_alpha - self.n_beta) / 2

    @classmethod
    def from_tesla(cls, Z, B, n_alpha, n_beta):
        return cls(Z=Z, B=B / B0, n_alpha=n_alpha, n_beta=n_beta)


@dataclass(frozen=True, order=True)
class Sector:
    spin: int
    m: int
    parity: int = 1

    def __post_init__(self):
        if self.spin not in (-1, 1) or self.parity not in (-1, 1) or (not isinstance(self.m, int)):
            raise ValueError('invalid sector')


def _normalize_labels(items):
    """Keep the old tuple notation; also accept scalar m and lists."""
    if isinstance(items, int):
        items = (items,)
    return tuple((item if isinstance(item, int) else tuple(item) for item in items))


def _explicit_occupations(alpha, beta):
    result = {}
    for spin, items in ((1, alpha), (-1, beta)):
        for m, parity, root in items:
            sector = Sector(spin, m, parity)
            if not isinstance(root, int) or root < 0 or root in result.get(sector, []):
                raise ValueError('duplicate/negative root')
            result.setdefault(sector, []).append(root)
    return {sector: sorted(roots) for sector, roots in result.items()}


def _spin_candidates(items):
    """Enumerate parity counts at fixed m, occupying the lowest free roots.

    Explicit labels are preserved; an integer label reserves one additional
    orbital of that m. Repeated m is allowed, but duplicate spin orbitals are not.
    """
    fixed = tuple((item for item in items if not isinstance(item, int)))
    counts = Counter((item for item in items if isinstance(item, int)))
    if not counts:
        yield fixed
        return
    groups = list(counts.items())
    reserved = set(fixed)
    for even_counts in product(*(range(count, -1, -1) for _, count in groups)):
        additional = []
        for (m, count), n_even in zip(groups, even_counts):
            for parity, n_needed in ((1, n_even), (-1, count - n_even)):
                root = 0
                while n_needed:
                    label = (m, parity, root)
                    if label not in reserved:
                        additional.append(label)
                        n_needed -= 1
                    root += 1
        yield (fixed + tuple(additional))


@dataclass(frozen=True)
class Configuration:
    """Electron occupations per spin.

    Entries may be explicit (m, parity, root) or simply m. Integer entries
    request an SCF search over parity populations, with lowest free roots in
    each sector. They do not impose an even parity or a specific excited root.
    """

    alpha: tuple[Occupation, ...] = ()
    beta: tuple[Occupation, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, 'alpha', _normalize_labels(self.alpha))
        object.__setattr__(self, 'beta', _normalize_labels(self.beta))

    @property
    def is_explicit(self) -> bool:
        return all((not isinstance(item, int) for item in (*self.alpha, *self.beta)))

    def occupations(self):
        if not self.is_explicit:
            raise ValueError('shorthand configuration must be resolved by run_uhf or candidates()')
        return _explicit_occupations(self.alpha, self.beta)

    def validate(self, sys):
        if (len(self.alpha), len(self.beta)) != (sys.n_alpha, sys.n_beta):
            raise ValueError('electron counts differ')
        # Validate explicit labels even in a mixed configuration.
        _explicit_occupations(
            (item for item in self.alpha if not isinstance(item, int)),
            (item for item in self.beta if not isinstance(item, int)),
        )

    def candidates(self):
        """Yield explicit configurations with the requested m populations."""
        _explicit_occupations(
            (item for item in self.alpha if not isinstance(item, int)),
            (item for item in self.beta if not isinstance(item, int)),
        )
        for alpha in _spin_candidates(self.alpha):
            for beta in _spin_candidates(self.beta):
                yield Configuration(alpha, beta)

    @property
    def M(self):
        return sum((item if isinstance(item, int) else item[0] for item in (*self.alpha, *self.beta)))

    @property
    def Sz(self):
        return (len(self.alpha) - len(self.beta)) / 2


BE_PLUS = {
    '1s2_2s': Configuration(((0, 1, 0),), ((0, 1, 0), (0, 1, 1))),
    '1s2_2p-1': Configuration(((0, 1, 0),), ((0, 1, 0), (-1, 1, 0))),
    '1s_2p-1_3d-2': Configuration((), ((0, 1, 0), (-1, 1, 0), (-2, 1, 0))),
}
