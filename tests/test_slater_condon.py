"""Check Slater--Condon against direct second quantization, independently."""
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from ci.excitation import determinant_excitations, excitation_between, excitation_degree
from ci.slater_condon import SlaterCondon
from ci.space import FCISpace, SCISpace
from integrals.tensor import IntegralEngine


class ArrayIntegrals:
    """Test-only real spin-orbital integral provider."""
    def __init__(self, basis, h, g):
        self.basis, self.h, self.g = basis, h, g

    def one(self, p, q):
        return self.h[p, q]

    def antisym(self, p, q, r, s):
        return self.g[p, q, r, s] - self.g[p, q, s, r]


def synthetic(na=2, nb=2, symmetry=False, interleave=True):
    # Deliberately interleave global alpha/beta indices to detect phase bugs.
    spin = np.array([1, -1] * 4 if interleave else [1] * 4 + [-1] * 4)
    m = np.array([0, 0, 1, -1, -1, 1, 0, 0]) if symmetry else np.zeros(8, int)
    parity = np.array([1, 1, -1, -1, -1, -1, 1, 1]) if symmetry else np.ones(8, int)
    basis = SimpleNamespace(n_orbitals=8, spin_values=spin, m_values=m,
        occupied_indices=tuple(np.flatnonzero(spin == 1)[:na]) + tuple(np.flatnonzero(spin == -1)[:nb]),
        result=SimpleNamespace(system=SimpleNamespace(n_alpha=na, n_beta=nb)))
    rng = np.random.default_rng(42)
    h = rng.normal(size=(8, 8))
    h = (h + h.T) / 2
    g = rng.normal(size=(8,) * 4)
    # Real Hermitian and particle-interchange symmetric physicist integrals.
    g = (g + g.transpose(2, 3, 0, 1)) / 2
    g = (g + g.transpose(1, 0, 3, 2)) / 2
    for p, q in np.ndindex(h.shape):
        if (spin[p], m[p], parity[p]) != (spin[q], m[q], parity[q]):
            h[p, q] = 0
    for p, q, r, s in np.ndindex(g.shape):
        if (spin[p] != spin[r] or spin[q] != spin[s]
                or m[p] + m[q] != m[r] + m[s]
                or parity[p] * parity[q] != parity[r] * parity[s]):
            g[p, q, r, s] = 0
    return basis, h, g, parity


def direct_hamiltonian(space, h, g):
    """Independent occupation-list application of all second-quantized terms.

    Uses raw g with factor 1/2, not antisymmetrized integrals, bit operations,
    excitation_between, or Slater--Condon formulas. Operates in alpha-then-beta
    canonical order even when global integral indices are interleaved.
    """
    orbitals = space.alpha_orbitals + space.beta_orbitals
    order = {p: i for i, p in enumerate(orbitals)}
    occs = [space.occupied(*d) for d in space]
    lookup = {o: i for i, o in enumerate(occs)}
    H = np.zeros((len(occs), len(occs)))

    def apply(occ, operations):
        occ = list(occ)
        sign = 1
        for create, p in operations:
            if create:
                if p in occ:
                    return None
                pos = sum(order[q] < order[p] for q in occ)
                occ.insert(pos, p)
            else:
                if p not in occ:
                    return None
                pos = occ.index(p)
                occ.pop(pos)
            sign *= (-1) ** pos
        return tuple(occ), sign

    terms = [(h[p, q], ((False, q), (True, p))) for p, q in zip(*np.nonzero(h))]
    terms += [(0.5 * g[p, q, r, s], ((False, r), (False, s), (True, q), (True, p)))
              for p, q, r, s in zip(*np.nonzero(g))]
    for j, occ in enumerate(occs):
        for value, ops in terms:
            result = apply(occ, ops)
            if result is not None and result[0] in lookup:
                H[lookup[result[0]], j] += value * result[1]
    return H


@pytest.mark.parametrize('na,nb,symmetry,interleave', [
    (2, 2, False, True), (2, 2, True, True), (1, 2, False, False),
    (0, 3, False, True), (1, 0, True, False),
])
def test_against_second_quantization(na, nb, symmetry, interleave):
    basis, h, g, parity = synthetic(na, nb, symmetry, interleave)
    space = FCISpace(basis)
    sc = SlaterCondon(space, ArrayIntegrals(basis, h, g))
    dets = list(space)
    H = np.array([[sc(bra, ket) for ket in dets] for bra in dets])
    expected = direct_hamiltonian(space, h, g)
    np.testing.assert_allclose(H, expected, rtol=0, atol=2e-13)
    np.testing.assert_allclose(H, H.T, rtol=0, atol=2e-13)
    np.testing.assert_allclose([sc.diagonal(d) for d in dets], H.diagonal(), rtol=0, atol=2e-13)
    for j, ket in enumerate(dets):
        for x in determinant_excitations(space, *ket, conserve_m=False):
            i = space.index(*x.target)
            assert sc.element_from_excitation(ket, x) == pytest.approx(H[i, j], abs=2e-13)
        for i, bra in enumerate(dets):
            if excitation_degree(bra, ket) > 2:
                assert H[i, j] == 0
            if symmetry:
                pi = np.prod(parity[list(space.occupied(*bra))])
                pj = np.prod(parity[list(space.occupied(*ket))])
                if space.magnetic_number(*bra) != space.magnetic_number(*ket) or pi != pj:
                    assert H[i, j] == 0


def test_fixed_m_and_selected_external():
    basis, h, g, _ = synthetic(symmetry=True)
    full = FCISpace(basis)
    fixed = FCISpace(basis, M=0)
    engine = ArrayIntegrals(basis, h, g)
    expected = direct_hamiltonian(full, h, g)
    dets = list(fixed)
    selected = SCISpace(basis, determinants=dets[::2], M=0)
    for space in (fixed, selected):
        sc = SlaterCondon(space, engine)
        for bra, ket in product(full, space):
            assert sc(bra, ket) == pytest.approx(expected[full.index(*bra), full.index(*ket)], abs=2e-13)
    # In particular, an unselected same-M target can couple to a selected ket.
    assert any(abs(expected[full.index(*a), full.index(*b)]) > 1e-8
               for a in dets[1::2] for b in selected)


def test_triples_do_not_evaluate_integrals():
    basis, _, _, _ = synthetic()
    space = FCISpace(basis)
    sc = SlaterCondon(space, SimpleNamespace(basis=basis))  # no one/antisym methods
    source = space.reference
    target = next(d for d in space if excitation_degree(source, d) == 3)
    assert sc(target, source) == 0
    assert sc.element_from_excitation(source, excitation_between(space, source, target)) == 0
    with pytest.raises(ValueError):
        sc((0, 0), source)
    with pytest.raises(ValueError, match='same orbital basis'):
        SlaterCondon(space, SimpleNamespace(basis=object()))


def test_real_uhf_integrals():
    from grid.mesh import make_atomic_mesh
    from orbitals.basis import build_orbital_basis
    from orbitals.solver import add_virtuals
    from scf.system import ElectronicSystem, Configuration
    from scf.uhf import run_uhf

    system = ElectronicSystem(4, 1, 2, B=0.2)
    result = run_uhf(system, grid=make_atomic_mesh(16, 16),
                     configuration=Configuration(alpha=[(0, 1, 0)], beta=[(0, 1, 0), (0, 1, 1)]))
    assert result.converged
    add_virtuals(result, n_alpha=3, n_beta=4, sectors=[(0, 1), (0, -1), (-1, 1)], tol=1e-6)
    basis = build_orbital_basis(result)
    space = FCISpace(basis)
    engine = IntegralEngine(basis)
    sc = SlaterCondon(space, engine)
    assert sc.diagonal(space.reference) == pytest.approx(result.energy, abs=1e-8)
    dets = list(space)
    H = np.array([[sc(a, b) for b in dets] for a in dets])
    h, g = engine.dense()
    expected = direct_hamiltonian(space, h, g)
    np.testing.assert_allclose(H, expected, rtol=0, atol=1e-10)
    np.testing.assert_allclose(H, H.T, rtol=0, atol=1e-10)
    for d in dets:
        assert sc.diagonal(d) == pytest.approx(engine.determinant_energy(space.occupied(*d)), abs=1e-10)
    for x in determinant_excitations(space, *space.reference):
        if x.degree == 1:
            assert abs(sc.element_from_excitation(space.reference, x)) < 2e-6
