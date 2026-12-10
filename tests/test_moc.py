"""MOC against independent second quantization and explicit CI."""
import numpy as np
import pytest
from scipy.sparse.linalg import eigsh

from ci.sigma.moc import MOC
from ci.space import FCISpace, SCISpace
from ci.hamiltonian import build_ci_hamiltonian
from tests.test_slater_condon import ArrayIntegrals, synthetic, direct_hamiltonian


class RawIntegrals(ArrayIntegrals):
    def two(self, p, q, r, s):
        return self.g[p, q, r, s]


@pytest.mark.parametrize('na,nb,symmetry,interleave', [
    (2, 2, False, True), (2, 2, True, True), (1, 2, False, False),
    (0, 3, False, True), (1, 0, True, False), (4, 4, True, True),
    (1, 1, True, True), (0, 0, False, True), (3, 1, True, False),
])
@pytest.mark.parametrize('cache_bytes', [0, 2**20])
def test_moc_against_operators(na, nb, symmetry, interleave, cache_bytes):
    basis, h, g, _ = synthetic(na, nb, symmetry, interleave)
    space = FCISpace(basis)
    engine = RawIntegrals(basis, h, g)
    moc = MOC(space, engine, cache_bytes=cache_bytes)
    H = direct_hamiltonian(space, h, g)
    np.testing.assert_allclose(moc.diagonal(), H.diagonal(), atol=2e-13, rtol=0)
    # Compare every column, including phase, diagonal links and mixed doubles.
    for i, c in enumerate(np.eye(len(H))):
        np.testing.assert_allclose(moc(c), H[:, i], atol=2e-13, rtol=0)
    c = np.random.default_rng(42).normal(size=len(H))
    np.testing.assert_allclose(moc(c), H @ c, atol=2e-12, rtol=0)
    assert moc.cached_bytes <= cache_bytes
    # No integral calls allowed in subsequent contractions.
    def fail(*args):
        raise AssertionError('unexpected integral evaluation')
    engine.one = engine.two = engine.antisym = fail
    np.testing.assert_allclose(moc(c), H @ c, atol=2e-12, rtol=0)


@pytest.mark.parametrize('M', [-2, -1, 0, 1, 2, 99])
def test_fixed_M(M):
    basis, h, g, _ = synthetic(symmetry=True)
    space = FCISpace(basis, M=M)
    moc = MOC(space, RawIntegrals(basis, h, g))
    H = direct_hamiltonian(space, h, g)
    np.testing.assert_allclose(moc.diagonal(), H.diagonal(), atol=2e-13, rtol=0)
    for i, c in enumerate(np.eye(len(H))):
        np.testing.assert_allclose(moc(c), H[:, i], atol=2e-13, rtol=0)
    np.testing.assert_allclose(moc(np.ones(len(H))), H @ np.ones(len(H)), atol=2e-12, rtol=0)


def test_eigsh_and_validation():
    basis, h, g, _ = synthetic(symmetry=True)
    space = FCISpace(basis)
    engine = RawIntegrals(basis, h, g)
    moc = MOC(space, engine)
    H = build_ci_hamiltonian(space, engine)
    e, c = eigsh(moc.aslinearoperator(), k=3, which='SA', tol=1e-12,
                 v0=np.random.default_rng(0).normal(size=len(H)))
    np.testing.assert_allclose(e, np.linalg.eigvalsh(H)[:3], atol=1e-11, rtol=0)
    np.testing.assert_allclose(H @ c, c * e, atol=1e-10, rtol=0)
    with pytest.raises(ValueError):
        moc(np.ones((len(H), 1)))
    with pytest.raises(TypeError):
        moc(np.ones(len(H), complex))
    with pytest.raises(TypeError):
        MOC(SCISpace(basis, determinants=[space.reference]), engine)
    with pytest.raises(MemoryError):
        MOC(space, engine, max_workspace_bytes=0)
    with pytest.raises(MemoryError):
        MOC(space, engine, max_integral_bytes=0)
    with pytest.raises(ValueError):
        MOC(space, engine, cache_bytes=-1)


def test_real_be_plus_unequal_spin_spaces():
    from grid.mesh import make_atomic_mesh
    from orbitals.basis import build_orbital_basis
    from orbitals.virtuals import add_correlation_virtuals
    from scf.system import ElectronicSystem, Configuration
    from scf.uhf import run_uhf
    from integrals.tensor import IntegralEngine

    result = run_uhf(ElectronicSystem(4, 1, 2, B=0.2),
                     grid=make_atomic_mesh(16, 16),
                     configuration=Configuration(alpha=[(0, 1, 0)], beta=[(0, 1, 0), (0, 1, 1)]))
    assert result.converged
    add_correlation_virtuals(result, {(0, 1): 2, (-1, 1): 1, (1, 1): 1, (0, -1): 1}, omega=10)
    basis = build_orbital_basis(result)
    engine = IntegralEngine(basis)
    for M in (None, 0, -1):
        space = FCISpace(basis, M=M)
        H = build_ci_hamiltonian(space, engine)
        moc = MOC(space, engine)
        np.testing.assert_allclose(moc.diagonal(), H.diagonal(), atol=1e-10, rtol=0)
        c = np.random.default_rng(42).normal(size=len(H))
        np.testing.assert_allclose(moc(c), H @ c, atol=1e-10, rtol=0)
        if space.contains(*space.reference):
            assert moc.diagonal()[space.index(*space.reference)] == pytest.approx(result.energy, abs=1e-8)
