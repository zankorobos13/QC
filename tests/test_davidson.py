"""Davidson accuracy, restart, matrix-free accounting and real CI integration."""
import numpy as np
import pytest
from scipy.sparse.linalg import LinearOperator, eigsh

from ci.davidson import davidson
from ci.sigma.moc import MOC
from ci.space import FCISpace
from ci.hamiltonian import build_ci_hamiltonian
from tests.test_moc import RawIntegrals
from tests.test_slater_condon import synthetic, direct_hamiltonian


def assert_eigenpairs(result, H, k, tol=1e-9):
    assert result.converged
    np.testing.assert_allclose(result.energies, np.linalg.eigvalsh(H)[:k], atol=tol, rtol=0)
    np.testing.assert_allclose(result.coefficients.T @ result.coefficients, np.eye(k), atol=1e-11, rtol=0)
    residuals = np.linalg.norm(H @ result.coefficients - result.coefficients * result.energies, axis=0)
    assert max(residuals) <= tol * 1.01
    np.testing.assert_allclose(residuals, result.residual_norms, atol=1e-12, rtol=0)


@pytest.mark.parametrize('k,limit', [(1, 10), (3, 12), (3, 40), (50, 50)])
def test_diagonally_dominant_and_restart(k, limit):
    rng = np.random.default_rng(42)
    H = rng.normal(size=(50, 50)) * .1
    H = (H + H.T) / 2 + np.diag(np.arange(50) * .5)
    calls = []
    def action(c):
        calls.append(c.copy())
        return H @ c
    r = davidson(action, H.diagonal(), k, max_subspace=limit)
    assert_eigenpairs(r, H, k)
    assert r.matvecs == len(calls)
    assert r.subspace_dimension <= limit
    if limit <= 12:
        assert r.restarts > 0


@pytest.mark.parametrize('k', [1, 2, 3])
def test_degenerate_disconnected_sectors(k):
    H = np.diag([2., 2., 2., 3., 4., 5., 6., 7.])
    H[:3, :3] -= 3 * np.eye(3)
    # Deliberately start in the wrong invariant subspace.
    r = davidson(H.__matmul__, H.diagonal(), k, initial=np.eye(8)[:, 3:3+k], max_subspace=8)
    assert_eigenpairs(r, H, k)


def test_single_dimension():
    r = davidson(lambda x: -7 * x, [-7.], max_subspace=1)
    assert r.converged and r.matvecs == 1 and r.energies[0] == -7


def test_zero_denominator_and_dependent_guesses():
    H = np.array([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])
    r = davidson(H.__matmul__, H.diagonal(), initial=np.array([[1., 1.], [0., 0.], [0., 0.]]))
    assert_eigenpairs(r, H, 1)


def test_nonconvergence_is_reported():
    H = np.diag(np.arange(10.)) + np.ones((10, 10))
    r = davidson(H.__matmul__, H.diagonal(), max_iterations=1, tol=1e-14)
    assert not r.converged and r.iterations == 1 and r.matvecs == 2


@pytest.mark.parametrize('kwargs', [{'n_roots': 0}, {'n_roots': 5}, {'max_subspace': 1},
                                    {'tol': 0}, {'max_iterations': 0}, {'denominator_floor': 0},
                                    {'initial': np.zeros(3)}])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        davidson(lambda x: x, np.ones(4), **kwargs)


def test_invalid_operator():
    with pytest.raises(ValueError):
        davidson(lambda x: x[:, None], np.ones(4))
    with pytest.raises(ValueError):
        davidson(lambda x: np.full(4, np.nan), np.ones(4))
    with pytest.raises(TypeError):
        davidson(lambda x: x.astype(complex), np.ones(4))


@pytest.mark.parametrize('M', [None, 0, -1])
def test_moc_against_independent_hamiltonian(M):
    basis, h, g, _ = synthetic(symmetry=True)
    space = FCISpace(basis, M=M)
    moc = MOC(space, RawIntegrals(basis, h, g))
    H = direct_hamiltonian(space, h, g)
    k = min(3, len(H))
    r = davidson(moc, moc.diagonal(), k)
    assert_eigenpairs(r, H, k)


def test_real_li_moc_and_arpack():
    from grid.mesh import make_atomic_mesh
    from orbitals.basis import build_orbital_basis
    from orbitals.virtuals import add_correlation_virtuals
    from scf.system import ElectronicSystem, Configuration
    from scf.uhf import run_uhf
    from integrals.tensor import IntegralEngine

    result = run_uhf(ElectronicSystem(3, 1, 2, B=1),
                     grid=make_atomic_mesh(16, 16),
                     configuration=Configuration(alpha=[(0, 1, 0)], beta=[(0, 1, 0), (0, 1, 1)]))
    assert result.converged
    add_correlation_virtuals(result, {(0, 1): 3, (0, -1): 2, (-1, 1): 2, (1, 1): 2}, omega=4)
    basis = build_orbital_basis(result)
    space = FCISpace(basis, M=0)
    engine = IntegralEngine(basis)
    moc = MOC(space, engine)
    H = build_ci_hamiltonian(space, engine)
    r = davidson(moc, moc.diagonal(), 2)
    assert_eigenpairs(r, H, 2)
    e, c = eigsh(moc.aslinearoperator(), k=2, which='SA', tol=1e-12)
    np.testing.assert_allclose(r.energies, e, atol=1e-10, rtol=0)
    np.testing.assert_allclose(moc.aslinearoperator() @ c, c * e, atol=1e-9, rtol=0)


def test_default_guess_does_not_stop_at_disconnected_diagonal_state():
    H = np.diag([0., 10., 10., 100., 100., 100., 100., 100.])
    H[1, 2] = H[2, 1] = -12.
    r = davidson(H.__matmul__, H.diagonal(), max_subspace=8)
    assert_eigenpairs(r, H, 1)
