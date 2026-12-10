"""Tests of compact virtuals, independent projected solve and physical CI."""
from collections import Counter

import numpy as np
import pytest
from scipy.linalg import eigh, null_space

from ci.hamiltonian import build_ci_hamiltonian
from ci.space import FCISpace
from grid.mesh import make_atomic_mesh
from integrals.tensor import IntegralEngine
from orbitals.basis import build_orbital_basis
from orbitals.solver import add_virtuals
from orbitals.virtuals import add_correlation_virtuals, _confined_subspace
from scf.fock import Fock
from scf.system import BE_PLUS, Configuration, ElectronicSystem, Sector
from scf.uhf import run_uhf


@pytest.fixture(scope='module')
def be_plus():
    return run_uhf(ElectronicSystem(4, 1, 2), grid=make_atomic_mesh(16, 16),
                   configuration=BE_PLUS['1s2_2s'])


def frozen_fock(result):
    groups = {o.sector for o in result.occupied}
    C = {s: np.column_stack([o.q for o in result.occupied if o.sector == s])
         for s in groups}
    return Fock(result.system, result.grid, result.poisson, C)


def test_constrained_inverse_against_dense(be_plus):
    fock = frozen_fock(be_plus)
    sector = Sector(-1, 0, 1)
    O = fock.occupied[sector]
    omega = 6.0
    V = _confined_subspace(fock, sector, 4, O, omega)
    # Independent dense diagonalization in an explicit orthogonal complement.
    P = null_space(O.T)
    A = fock.local(sector).toarray() + np.diag(0.5 * (omega * be_plus.grid.radius)**2)
    _, U = eigh(P.T @ A @ P, subset_by_index=[0, 3])
    assert np.linalg.norm(O.T @ V) < 1e-12
    assert np.allclose(np.linalg.svd((P @ U).T @ V, compute_uv=False), 1, atol=1e-9)


def test_counts_occupied_and_physical_fock(be_plus):
    occupied = list(be_plus.occupied)
    energy = be_plus.energy
    alpha = {(0, 1): 3, (0, -1): 2, (-1, 1): 1, (1, 1): 1}
    beta = {(0, 1): 2, (0, -1): 1, (-1, 1): 2, (1, 1): 2}
    add_correlation_virtuals(be_plus, alpha, beta, omega=6)
    basis = build_orbital_basis(be_plus)
    assert basis.check_orthonormality(1e-10)
    assert all(a is b for a, b in zip(occupied, be_plus.occupied))
    assert be_plus.energy == energy
    counts = Counter(o.sector for o in basis.orbitals if not o.occupied)
    assert counts == {Sector(spin, m, p): n for spin, mapping in ((1, alpha), (-1, beta))
                      for (m, p), n in mapping.items()}
    fock = frozen_fock(be_plus)
    for s in counts:
        orbitals = [o for o in basis.orbitals if o.sector == s and not o.occupied]
        V = np.column_stack([o.q for o in orbitals])
        assert np.allclose(V.T @ fock.apply(s, V), np.diag([o.energy for o in orbitals]),
                           rtol=0, atol=1e-10)
    assert IntegralEngine(basis).determinant_energy() == pytest.approx(energy, abs=1e-9)
    assert len({(o.sector, o.root) for o in basis.orbitals}) == basis.n_orbitals


def test_nested_spaces_and_correlation(be_plus):
    small = {(0, 1): 2, (0, -1): 1, (-1, 1): 1, (1, 1): 1}
    large = {**small, (0, 1): 3, (0, -1): 2}
    add_correlation_virtuals(be_plus, small, omega=6)
    b1 = build_orbital_basis(be_plus)
    e1 = eigh(build_ci_hamiltonian(FCISpace(b1, M=0)), subset_by_index=[0, 0])[0][0]
    add_correlation_virtuals(be_plus, large, omega=6)
    b2 = build_orbital_basis(be_plus)
    e2 = eigh(build_ci_hamiltonian(FCISpace(b2, M=0)), subset_by_index=[0, 0])[0][0]
    for s in {o.sector for o in b1.orbitals}:
        U = np.column_stack([o.q for o in b1.orbitals if o.sector == s])
        V = np.column_stack([o.q for o in b2.orbitals if o.sector == s])
        assert np.linalg.norm(U - V @ (V.T @ U)) < 1e-8
    assert e2 <= e1 + 1e-9
    assert e2 < be_plus.energy - 1e-3


def test_empty_and_legacy_mode(be_plus):
    add_correlation_virtuals(be_plus, {}, {(0, 1): 1, (1, 1): 0})
    assert len(be_plus.orbital_energies_alpha) == 1
    assert len(be_plus.orbital_energies_beta) == 3
    add_correlation_virtuals(be_plus, {})
    assert len(be_plus.orbitals) == 3
    add_virtuals(be_plus, n_alpha=2, n_beta=3, sectors=[(0, 1)], tol=1e-6)
    assert len(be_plus.orbitals) == 5


@pytest.mark.parametrize('counts,omega', [({(0, 0): 1}, 1), ({(0, 1): -1}, 1),
    ({(0, 1): 1.5}, 1), ({(0, 1): True}, 1), ({(0, 1): 1}, 0),
    ({(0, 1): 1}, np.inf), ({(0, 1): 10000}, 1)])
def test_invalid_inputs(be_plus, counts, omega):
    before = tuple(be_plus.orbitals)
    with pytest.raises(ValueError):
        add_correlation_virtuals(be_plus, counts, omega=omega)
    assert all(a is b for a, b in zip(before, be_plus.orbitals))
    assert len(before) == len(be_plus.orbitals)


def test_nonzero_field_and_empty_spin():
    result = run_uhf(ElectronicSystem(1, 0, 1, B=0.7), grid=make_atomic_mesh(16, 16),
                     configuration=Configuration(beta=[(0, 1, 0)]))
    add_correlation_virtuals(result, {}, {(0, 1): 2, (-1, 1): 2, (1, 1): 2}, omega=1)
    basis = build_orbital_basis(result)
    assert basis.check_orthonormality(1e-10)
    assert len(result.orbital_energies_alpha) == 0
    assert len(result.orbital_energies_beta) == 7
    assert IntegralEngine(basis).determinant_energy() == pytest.approx(result.energy, abs=1e-9)
