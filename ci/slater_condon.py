"""Slater--Condon matrix elements in the canonical UHF spin-orbital basis.

Convention: H[I,J] = <I|H|J>, with J the source (ket), I the target (bra).
IntegralEngine uses g[p,q,r,s] = <pq|1/r12|rs> and antisym(p,q,r,s)
= g[p,q,r,s] - g[p,q,s,r]. The determinant phase is alpha then beta,
with increasing spin-local orbital indices, as in ci.excitation.

No CI matrix, link table or sigma algorithm is constructed here. The same
kernel can be used for FCI, SCI and external determinants in selection/PT2.
"""
from itertools import combinations

from ci.excitation import DeterminantExcitation, excitation_between, excitation_degree
from ci.space import CISpace, Determinant
from integrals.tensor import IntegralEngine


class SlaterCondon:
    """Evaluate individual electronic Hamiltonian matrix elements on demand.

    Parameters
    ----------
    space : CISpace
        Supplies the orbital mapping and determinant convention.
    engine : IntegralEngine, optional
        Integral provider in exactly the same orbital basis. Reuse an existing
        engine to retain its Poisson-potential cache. If omitted, construct one.

    Valid determinant masks need not be stored in space (useful for SCI/PT2).
    Spin, total m and z-parity selection rules are enforced by IntegralEngine.
    No arbitrary integral threshold or energy approximation is introduced.
    """

    def __init__(self, space: CISpace, engine: IntegralEngine | None = None):
        self.space = space
        self.engine = IntegralEngine(space.basis) if engine is None else engine
        if self.engine.basis is not space.basis:
            raise ValueError('integral engine and CI space must share the same orbital basis')

    def diagonal(self, determinant: Determinant) -> float:
        """H_II = sum_i h_ii + sum_{i<j} <ij||ij>."""
        occupied = self.space.occupied(*determinant)
        one = sum(self.engine.one(i, i) for i in occupied)
        two = sum(self.engine.antisym(i, j, i, j)
                  for i, j in combinations(occupied, 2))
        return one + two

    def element(self, bra: Determinant, ket: Determinant) -> float:
        """Return <bra|H|ket>, with masks (alpha, beta), not CI indices."""
        a, b = bra
        c, d = ket
        bra = (self.space.alpha.validate(a), self.space.beta.validate(b))
        ket = (self.space.alpha.validate(c), self.space.beta.validate(d))
        degree = excitation_degree(ket, bra)
        if degree > 2:
            return 0.0
        if degree == 0:
            return self.diagonal(ket)
        excitation = excitation_between(self.space, source=ket, target=bra)
        return self.element_from_excitation(ket, excitation)

    def element_from_excitation(self, source: Determinant,
                                excitation: DeterminantExcitation) -> float:
        """Return <excitation.target|H|source> using a precomputed excitation.

        The record MUST come from excitation_between or determinant_excitations
        for this source and orbital basis. Its sign and orbital indices are
        trusted, avoiding repeated excitation detection in a future CI loop.
        Holes and particles are global integral indices in canonical order.
        """
        degree = excitation.degree
        if degree > 2:
            return 0.0
        if degree == 0:
            return self.diagonal(source)
        if degree == 1:
            (r,), (p,) = excitation.holes, excitation.particles
            common = (i for i in self.space.occupied(*source) if i != r)
            value = self.engine.one(p, r) + sum(
                self.engine.antisym(p, i, r, i) for i in common)
        else:
            r, s = excitation.holes
            p, q = excitation.particles
            value = self.engine.antisym(p, q, r, s)
        return excitation.sign * value

    __call__ = element
