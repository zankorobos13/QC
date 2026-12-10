"""Tests for the explicit CI reference matrix and its storage convention."""
import numpy as np
import pytest
from scipy.linalg import eigh

from ci.hamiltonian import build_ci_hamiltonian
from ci.slater_condon import SlaterCondon
from ci.space import FCISpace, SCISpace
from tests.test_slater_condon import ArrayIntegrals, synthetic, direct_hamiltonian


@pytest.mark.parametrize('na,nb,symmetry,interleave', [
    (2, 2, False, True), (2, 2, True, True), (1, 2, False, False),
    (0, 3, False, True), (1, 0, True, False),
])
def test_dense_matrix_against_direct_operators(na, nb, symmetry, interleave):
    basis, h, g, _ = synthetic(na, nb, symmetry, interleave)
    space = FCISpace(basis)
    H = build_ci_hamiltonian(space, ArrayIntegrals(basis, h, g))
    expected = direct_hamiltonian(space, h, g)
    assert H.dtype == np.float64
    assert H.shape == (space.n_determinants,) * 2
    np.testing.assert_array_equal(H, H.T)
    np.testing.assert_allclose(H, expected, atol=2e-13, rtol=0)
    for i, d in enumerate(space):
        assert space.address(*d) == i
    c = np.random.default_rng(2026).normal(size=len(H))
    np.testing.assert_allclose(H @ c, expected @ c, atol=2e-12, rtol=0)
    e, C = eigh(H)
    np.testing.assert_allclose(e, eigh(expected, eigvals_only=True), atol=2e-13, rtol=0)
    np.testing.assert_allclose(H @ C, C * e, atol=2e-13, rtol=0)
    assert e[0] <= H.diagonal().min() + 1e-12


def test_fixed_m_and_selected_projection():
    basis, h, g, _ = synthetic(symmetry=True)
    full = FCISpace(basis)
    engine = ArrayIntegrals(basis, h, g)
    H = build_ci_hamiltonian(full, engine)
    fixed = FCISpace(basis, M=0)
    selected = SCISpace(basis, determinants=list(fixed)[::-2], M=0)
    for space in (fixed, selected):
        addresses = [full.address(*d) for d in space]
        expected = H[np.ix_(addresses, addresses)]
        actual = build_ci_hamiltonian(space, engine)
        np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=0)
        np.testing.assert_allclose(actual, direct_hamiltonian(space, h, g), atol=2e-13, rtol=0)
    m = np.array([full.magnetic_number(*d) for d in full])
    assert np.all(H[m[:, None] != m[None, :]] == 0)


def test_unrestricted_sci_projection():
    basis, h, g, _ = synthetic(symmetry=True)
    full = FCISpace(basis)
    selected = SCISpace(basis, determinants=list(full)[::-3])
    engine = ArrayIntegrals(basis, h, g)
    H = build_ci_hamiltonian(full, engine)
    addresses = [full.address(*d) for d in selected]
    np.testing.assert_allclose(build_ci_hamiltonian(selected, engine),
                               H[np.ix_(addresses, addresses)], atol=2e-13, rtol=0)


def test_memory_guard_and_empty_space():
    basis, h, g, _ = synthetic()
    full = FCISpace(basis)
    engine = ArrayIntegrals(basis, h, g)
    required = 8 * full.n_determinants**2
    with pytest.raises(MemoryError, match='dense CI Hamiltonian'):
        build_ci_hamiltonian(full, max_bytes=required - 1)
    assert build_ci_hamiltonian(full, engine, max_bytes=required).nbytes == required
    with pytest.raises(ValueError, match='max_bytes'):
        build_ci_hamiltonian(full, engine, max_bytes=-1)
    for space in (FCISpace(basis, M=100), SCISpace(basis, determinants=[])):
        assert build_ci_hamiltonian(space, engine, max_bytes=0).shape == (0, 0)


def test_real_be_plus():
    from grid.mesh import make_atomic_mesh
    from orbitals.basis import build_orbital_basis
    from orbitals.solver import add_virtuals
    from scf.system import ElectronicSystem, Configuration
    from scf.uhf import run_uhf
    from integrals.tensor import IntegralEngine

    result = run_uhf(ElectronicSystem(4, 1, 2, B=0.2),
                     grid=make_atomic_mesh(16, 16),
                     configuration=Configuration(alpha=[(0, 1, 0)], beta=[(0, 1, 0), (0, 1, 1)]))
    assert result.converged
    add_virtuals(result, n_alpha=3, n_beta=4,
                 sectors=[(0, 1), (0, -1), (-1, 1)], tol=1e-6)
    basis = build_orbital_basis(result)
    space = FCISpace(basis)
    engine = IntegralEngine(basis)
    H = build_ci_hamiltonian(space, engine)
    sc = SlaterCondon(space, engine)
    np.testing.assert_allclose(H, [[sc(a, b) for b in space] for a in space], atol=1e-10, rtol=0)
    h, g = engine.dense()
    np.testing.assert_allclose(H, direct_hamiltonian(space, h, g), atol=1e-10, rtol=0)
    ref = space.index(*space.reference)
    assert H[ref, ref] == pytest.approx(result.energy, abs=1e-8)
    E, C = eigh(H, subset_by_index=[0, 0])
    assert E[0] <= H.diagonal().min() + 1e-10
    assert np.linalg.norm(H @ C[:, 0] - E[0] * C[:, 0]) < 1e-10
