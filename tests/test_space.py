"""Combinatorial and orbital-basis integration tests for CI spaces."""
from itertools import combinations, product
from math import comb
from types import SimpleNamespace

import numpy as np
import pytest

from ci.space import CISpace, FCISpace, SCISpace, StringSpace, occupied_indices
from orbitals.basis import Orbital, OrbitalBasis
from scf.system import ElectronicSystem, Sector


def basis_for(alpha_m, beta_m, n_alpha, n_beta, interleave=False):
    system = ElectronicSystem(4, n_alpha, n_beta)
    a = [Orbital(Sector(1, m, (-1)**i), i, float(i), np.array([1.]), i < n_alpha)
         for i, m in enumerate(alpha_m)]
    b = [Orbital(Sector(-1, m, (-1)**i), i, float(i), np.array([1.]), i < n_beta)
         for i, m in enumerate(beta_m)]
    orbitals = a + b if not interleave else b[:1] + a + b[1:]
    return OrbitalBasis(SimpleNamespace(system=system, converged=True), tuple(orbitals))


@pytest.mark.parametrize('k', range(9))
def test_all_addresses(k):
    for n in range(k + 1):
        expected = [sum(1 << p for p in occ) for occ in combinations(range(k), n)]
        full = StringSpace([0]*k, n)
        sparse = StringSpace([0]*k, n, strings=expected[::2])
        assert full.n_strings == comb(k, n)
        assert list(full) == expected
        for address, mask in enumerate(expected):
            assert full.address(mask) == sparse.address(mask) == address
            assert full.string(address) == sparse.string(address) == mask
            if address % 2 == 0:
                assert sparse.index(mask) == address // 2
            else:
                with pytest.raises(KeyError):
                    sparse.index(mask)


def test_olsen_pdf_example():
    """Reproduce the explicit order on page 2 of olsen_addressing.pdf."""
    # The PDF writes orbital 1 on the left; in our masks it is bit 0.
    # Its addresses start at 1, whereas Python addresses start at 0.
    expected_bits = [
        "11100", "11010", "11001", "10110", "10101",
        "10011", "01110", "01101", "01011", "00111",
    ]
    expected = [int(bits[::-1], 2) for bits in expected_bits]
    space = StringSpace([0] * 5, 3)
    assert space.n_strings == len(expected) == 10

    # Independently generate every three-electron occupation mask and
    # place it at the address returned by the implementation.
    ordered = [None] * space.n_strings
    for occ in combinations(range(5), 3):
        mask = sum(1 << p for p in occ)
        address = space.address(mask)
        assert 0 <= address < len(ordered)
        assert ordered[address] is None, "Duplicate string address"
        ordered[address] = mask

    actual_bits = [format(mask, "05b")[::-1] for mask in ordered]
    print("\nIndex | PDF   | Actual | Match")
    for i, (wanted, actual) in enumerate(zip(expected_bits, actual_bits)):
        print(f"{i:5d} | {wanted} | {actual}  | {wanted == actual}")

    assert actual_bits == expected_bits
    assert list(space.strings) == expected
    for index, mask in enumerate(expected):
        assert space.index(mask) == index
        assert space.string(index) == mask


def test_large_strings():
    s = StringSpace([0]*130, 65, strings=[])
    assert s.n_full_strings == comb(130, 65) > 2**64
    for a in (0, 1, 2**64 + 7, s.n_full_strings//2, s.n_full_strings-1):
        mask = s.string(a)
        assert type(mask) is int and mask.bit_count() == 65
        assert s.address(mask) == a
    assert list(occupied_indices(1 << 129)) == [129]


def test_fci_all_m_and_blocks():
    basis = basis_for([0,-1,1,0], [1,0,-1,0,2], 1, 2)
    space = FCISpace(basis)
    assert isinstance(space, CISpace)
    assert space.n_determinants == 40
    expected = set(product(space.alpha.strings, space.beta.strings))
    assert set(space) == expected
    assert len(list(space)) == len(expected)
    assert len(space.blocks_by_M) > 1
    assert not hasattr(space, 'determinants')
    c = np.arange(space.n_determinants, dtype=float)
    for i, (a,b) in enumerate(space):
        assert space.index(a,b) == i
        assert space.determinant(i) == (a,b)
        assert space.determinant_from_address(space.address(a,b)) == (a,b)
    assert {space.address(*d) for d in space} == set(range(40))
    assert sum(b.size for b in space.blocks) == 40
    for block in space.blocks:
        view = space.block_view(c, block)
        assert np.shares_memory(c, view)
        for i,j in np.ndindex(view.shape):
            a = space.alpha.strings[block.alpha_indices[i]]
            b = space.beta.strings[block.beta_indices[j]]
            assert space.magnetic_number(a,b) == block.M
            assert view[i,j] == space.index(a,b)


def test_selected_space():
    basis = basis_for([0,-1,1,0], [1,0,-1,0,2], 1, 2)
    full = FCISpace(basis)
    selected = [(4,9), (1,3), (4,3), (2,18)]
    space = SCISpace(basis, determinants=iter(selected))
    assert list(space) == selected
    assert space.alpha.strings == (1,2,4)
    assert space.beta.strings == (3,9,18)
    assert space.determinants.shape == (4,2)
    assert not space.determinants.flags.writeable
    for i,d in enumerate(selected):
        assert space.index(*d) == i
        assert space.address(*d) == full.address(*d)
    assert not space.contains(1,9)
    assert space.determinant_from_address(full.address(1,9)) == (1,9)
    replacement = space.with_determinants([(1,9), (4,3)])
    assert list(space) == selected
    assert replacement.index(4,3) == 1
    assert SCISpace(basis, determinants=[]).n_determinants == 0


@pytest.mark.parametrize('na,nb', [(0,2),(2,0),(1,1)])
def test_empty_spin_and_global_mapping(na,nb):
    basis = basis_for([0,1] if na else [], [-1,0] if nb else [], na, nb, interleave=True)
    space = FCISpace(basis)
    assert set(space.occupied(*space.reference)) == set(basis.occupied_indices)
    for d in space:
        assert space.from_occupied(space.occupied(*d)) == d
    sci = SCISpace(basis, determinants=[space.reference])
    assert sci.reference == space.reference


def test_invalid_inputs():
    basis = basis_for([0,1], [0,1], 1, 1)
    space = FCISpace(basis)
    for bad in (-1, 0, 3, 4):
        assert not space.contains(bad,1)
        with pytest.raises(ValueError):
            space.alpha.address(bad)
    with pytest.raises(TypeError):
        space.alpha.address(True)
    with pytest.raises(IndexError):
        space.determinant(-1)
    with pytest.raises(IndexError):
        space.alpha.string(2)
    with pytest.raises(ValueError):
        FCISpace(basis, 0, 2)
    with pytest.raises(ValueError):
        SCISpace(basis, determinants=[(1,1),(1,1)])
    with pytest.raises(ValueError):
        SCISpace(basis, determinants=[(4,1)])
    with pytest.raises(ValueError):
        space.from_occupied([0,0])


def test_real_uhf_basis_and_integrals():
    from grid.mesh import make_atomic_mesh
    from scf.uhf import run_uhf
    from scf.system import Configuration
    from orbitals.solver import add_virtuals
    from orbitals.basis import build_orbital_basis
    from integrals.tensor import IntegralEngine

    system = ElectronicSystem(1, 0, 1, B=0.2)
    result = run_uhf(system, grid=make_atomic_mesh(12, 12),
                     configuration=Configuration(beta=[(0, 1, 0)]))
    assert result.converged
    add_virtuals(result, n_alpha=0, n_beta=3, sectors=[(0,1),(-1,1)], tol=1e-6)
    basis = build_orbital_basis(result)
    space = FCISpace(basis)
    assert space.n_determinants == 3
    assert space.contains(*space.reference)
    assert IntegralEngine(basis).determinant_energy(space.occupied(*space.reference)) == pytest.approx(result.energy, abs=1e-8)
    assert set(space.occupied(*d) for d in space) == {(0,), (1,), (2,)}


@pytest.mark.parametrize('M', [-3, -2, -1, 0, 1, 2, 3, 4, 99])
def test_fci_fixed_m(M):
    basis = basis_for([0,-1,1,0], [1,0,-1,0,2], 1, 2)
    full = FCISpace(basis)
    space = FCISpace(basis, M=M)
    expected = [d for d in full if full.magnetic_number(*d) == M]
    assert space.M == M
    assert list(space) == expected
    assert space.n_determinants == len(expected)
    assert space.n_full_determinants == full.n_determinants
    assert set(space.blocks_by_M) == ({M} if expected else set())
    c = np.arange(space.n_determinants, dtype=float)
    for i, d in enumerate(expected):
        assert space.index(*d) == i
        assert space.determinant(i) == d
        assert space.address(*d) == full.address(*d)
    for d in full:
        assert space.determinant_from_address(full.address(*d)) == d
        assert space.contains(*d) == (full.magnetic_number(*d) == M)
        if full.magnetic_number(*d) != M:
            with pytest.raises(KeyError):
                space.index(*d)
    for block in space.blocks:
        assert block.M == M
        view = space.block_view(c, block)
        assert np.shares_memory(c, view)
        for i,j in np.ndindex(view.shape):
            d = (space.alpha.strings[block.alpha_indices[i]],
                 space.beta.strings[block.beta_indices[j]])
            assert view[i,j] == space.index(*d)
    assert space.reference == full.reference
    assert space.contains(*space.reference) == (full.magnetic_number(*full.reference) == M)
    if not expected:
        with pytest.raises(IndexError):
            space.determinant(0)


def test_sci_fixed_m():
    basis = basis_for([0,-1,1,0], [1,0,-1,0,2], 1, 2)
    full = FCISpace(basis)
    zero = [d for d in full if full.magnetic_number(*d) == 0]
    other = next(d for d in full if full.magnetic_number(*d) != 0)
    space = SCISpace(basis, determinants=zero[:2], M=0)
    assert list(space) == zero[:2]
    assert not space.contains(*other)
    assert space.determinant_from_address(full.address(*other)) == other
    with pytest.raises(ValueError, match='expected M=0'):
        SCISpace(basis, determinants=[other], M=0)
    with pytest.raises(ValueError, match='expected M=0'):
        space.with_determinants([other])
    replacement = space.with_determinants(zero[2:])
    assert replacement.M == 0
    assert list(replacement) == zero[2:]
    assert SCISpace(basis, determinants=[], M=0).M == 0
    for bad in (True, 1.5, '0'):
        with pytest.raises(TypeError):
            FCISpace(basis, M=bad)
        with pytest.raises(TypeError):
            SCISpace(basis, determinants=[], M=bad)
