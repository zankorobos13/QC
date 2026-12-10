"""Independent occupation-list checks of fermion signs and Olsen links."""
from itertools import combinations, product
from math import comb
from types import SimpleNamespace

import numpy as np
import pytest

from ci.excitation import (
    annihilate, create, excite, excite_double, excitation_degree,
    single_excitations, double_excitations, excitation_between,
    determinant_excitations, build_link_table,
)
from ci.space import FCISpace, SCISpace, StringSpace


def mask_of(occupied):
    return sum(1 << p for p in occupied)


def oracle(occupied, operations):
    """Independent list-based action; operations given in application order."""
    occupied = list(occupied)
    sign = 1
    for creation, p in operations:
        if creation:
            if p in occupied:
                return None
            pos = sum(q < p for q in occupied)
            occupied.insert(pos, p)
        else:
            if p not in occupied:
                return None
            pos = occupied.index(p)
            occupied.pop(pos)
        sign *= (-1) ** pos
    return mask_of(occupied), sign


def basis_for(am, bm, na, nb, interleave=False):
    # Use the same public OrbitalBasis interface as CISpace; no SCF needed.
    data = [(1, m, i < na) for i, m in enumerate(am)]
    beta = [(-1, m, i < nb) for i, m in enumerate(bm)]
    data = beta[:1] + data + beta[1:] if interleave else data + beta
    return SimpleNamespace(
        result=SimpleNamespace(system=SimpleNamespace(n_alpha=na, n_beta=nb)),
        n_orbitals=len(data), spin_values=[s for s, m, o in data],
        m_values=[m for s, m, o in data],
        occupied_indices=tuple(i for i, (s, m, o) in enumerate(data) if o),
    )


@pytest.mark.parametrize('k', range(7))
def test_fermion_operators(k):
    for n in range(k + 1):
        for occ in combinations(range(k), n):
            mask = mask_of(occ)
            for p in range(k):
                assert annihilate(mask, p) == oracle(occ, [(False, p)])
                assert create(mask, p) == oracle(occ, [(True, p)])
                for q in range(k):
                    assert excite(mask, p, q) == oracle(occ, [(False, q), (True, p)])
            # Exhaustive ordered doubles including repeated indices, not just
            # disjoint substitutions (Pauli zeros and operator order matter).
            if k <= 4:
                for p, q, r, s in product(range(k), repeat=4):
                    assert excite_double(mask, p, q, r, s) == oracle(
                        occ, [(False, r), (False, s), (True, q), (True, p)])


@pytest.mark.parametrize('k', range(8))
def test_string_generators(k):
    for n in range(k + 1):
        strings = StringSpace([0] * k, n)
        for source in strings:
            singles = list(single_excitations(source, k))
            doubles = list(double_excitations(source, k))
            assert len(singles) == n * (k - n)
            assert len(doubles) == comb(n, 2) * comb(k - n, 2)
            for rank, records in ((1, singles), (2, doubles)):
                expected = {t for t in strings if excitation_degree(source, t) == rank}
                assert len(records) == len(expected)
                assert {x.target for x in records} == expected
                occ = tuple(i for i in range(k) if source & (1 << i))
                for x in records:
                    if rank == 1:
                        ops = [(False, x.q), (True, x.p)]
                    else:
                        assert x.p < x.q and x.r < x.s
                        ops = [(False, x.r), (False, x.s), (True, x.q), (True, x.p)]
                    assert (x.target, x.sign) == oracle(occ, ops)


@pytest.mark.parametrize('include_diagonal', [True, False])
@pytest.mark.parametrize('selected', [True, False])
def test_link_table(include_diagonal, selected):
    full = StringSpace([0, -1, 1, 2, -2], 3)
    space = StringSpace(full.m_values, 3, strings=full.strings[1::3]) if selected else full
    table = build_link_table(space, include_diagonal=include_diagonal)
    assert table.shape == (space.n_strings, 6 + 3 * include_diagonal, 4)
    assert table.dtype == np.int32 and not table.flags.writeable
    for i, source in enumerate(space):
        occ = tuple(j for j in range(5) if source & (1 << j))
        expected = set()
        for p, q in product(range(5), repeat=2):
            if p == q and not include_diagonal:
                continue
            result = oracle(occ, [(False, q), (True, p)])
            if result is not None:
                target, sign = result
                expected.add((p, q, full.address(target), sign))
        assert set(map(tuple, table[i])) == expected
        assert len(expected) == table.shape[1]
        if include_diagonal:
            assert list(map(tuple, table[i, :3])) == [(q, q, full.address(source), 1) for q in occ]
    if selected:
        assert any(int(a) not in space.addresses for a in table[:, :, 2].ravel())


@pytest.mark.parametrize('interleave', [False, True])
@pytest.mark.parametrize('conserve_m', [False, True])
def test_determinant_generators(interleave, conserve_m):
    basis = basis_for([0, -1, 1, 0], [0, 1, -1, 2], 2, 2, interleave)
    space = FCISpace(basis)
    orbitals = space.alpha_orbitals + space.beta_orbitals
    for source in space:
        records = list(determinant_excitations(space, *source, conserve_m=conserve_m))
        expected = {t for t in space if 1 <= excitation_degree(source, t) <= 2
                    and (not conserve_m or space.magnetic_number(*source) == space.magnetic_number(*t))}
        assert len(records) == len(expected)
        assert {x.target for x in records} == expected
        source_occ = tuple(orbitals.index(p) for p in space.occupied(*source))
        for target in space:
            # Independent reference phase for any rank, including 0 and >2.
            target_occ = tuple(orbitals.index(p) for p in space.occupied(*target))
            holes = tuple(p for p in source_occ if p not in target_occ)
            particles = tuple(p for p in target_occ if p not in source_occ)
            result = oracle(source_occ, [(False, p) for p in holes] +
                            [(True, p) for p in reversed(particles)])
            x = excitation_between(space, source, target)
            assert x.holes == tuple(orbitals[p] for p in holes)
            assert x.particles == tuple(orbitals[p] for p in particles)
            assert x.degree == excitation_degree(source, target)
            assert result == (mask_of(target_occ), x.sign)
        for x in records:
            assert x == excitation_between(space, source, x.target)
            assert x.sign == excitation_between(space, x.target, source).sign


def test_fixed_m_and_mixed_double():
    basis = basis_for([0, 1], [0, -1], 1, 1)
    full = FCISpace(basis)
    fixed = FCISpace(basis, M=0)
    source = (1, 1)
    target = (2, 2)
    # Neither single conserves M; the mixed double does.
    assert len(list(fixed)) == 2
    for conserve_m in (True, False):
        records = list(determinant_excitations(fixed, *source, conserve_m=conserve_m))
        assert len(records) == 1 and records[0].target == target
        assert records[0].sign == 1
        assert records[0].holes == (0, 2) and records[0].particles == (1, 3)
    assert len(list(determinant_excitations(full, *source, conserve_m=False))) == 3
    with pytest.raises(ValueError):
        list(determinant_excitations(fixed, 2, 1))


def test_selected_internal_and_external():
    basis = basis_for([0, 0, 0], [0, 0, 0], 1, 1)
    source = (1, 1)
    selected = SCISpace(basis, determinants=[(2, 2), source], M=0)
    full = FCISpace(basis, M=0)
    external_allowed = list(determinant_excitations(selected, *source))
    assert external_allowed == list(determinant_excitations(full, *source))
    assert len(external_allowed) == 8
    internal = list(determinant_excitations(selected, *source, internal_only=True))
    assert len(internal) == 1 and internal[0].target == (2, 2)
    assert selected.address(*internal[0].target) == 4
    assert selected.index(*internal[0].target) == 0


@pytest.mark.parametrize('na,nb', [(0, 2), (2, 0), (0, 0)])
def test_empty_spin(na, nb):
    space = FCISpace(basis_for([0] * (4 if na else 0), [0] * (4 if nb else 0), na, nb))
    for source in space:
        records = list(determinant_excitations(space, *source))
        assert {x.target for x in records} == {t for t in space if 1 <= excitation_degree(source, t) <= 2}
        for x in records:
            assert x == excitation_between(space, source, x.target)
    assert build_link_table(StringSpace([], 0)).shape == (1, 0, 4)
    assert build_link_table(StringSpace([0] * 4, 2, strings=[])).shape == (0, 6, 4)


def test_be_plus_counts():
    space = FCISpace(basis_for([0] * 10, [0] * 10, 1, 2))
    assert space.n_determinants == 450
    records = list(determinant_excitations(space, *space.reference))
    assert sum(x.degree == 1 for x in records) == 25
    assert sum(x.degree == 2 for x in records) == 172
    assert len({x.target for x in records}) == 197
    assert build_link_table(space.alpha).shape == (10, 10, 4)
    assert build_link_table(space.beta).shape == (45, 18, 4)


def test_large_masks_and_invalid_inputs():
    assert excite((1 << 129) | 1, 130, 0) == ((1 << 130) | (1 << 129), -1)
    assert annihilate(np.int64(5), np.int64(2)) == (1, -1)
    assert create(1, 0) is None and annihilate(1, 2) is None
    with pytest.raises(ValueError):
        create(-1, 0)
    with pytest.raises(ValueError):
        excite(1, -1, 0)
    with pytest.raises(TypeError):
        annihilate(True, 0)
    with pytest.raises(ValueError):
        excitation_degree(1, 3)
    with pytest.raises(ValueError):
        excitation_degree((1, 0), (0, 1))
    with pytest.raises(ValueError):
        list(single_excitations(8, 3))
    with pytest.raises(OverflowError):
        build_link_table(StringSpace([0] * 130, 65, strings=[]))
