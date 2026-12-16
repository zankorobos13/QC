"""Both selected matvec paths versus independent second quantization."""
from types import SimpleNamespace

import numpy as np
import pytest

from ci.davidson import davidson
from ci.hamiltonian import build_ci_hamiltonian
from ci.sigma.moc import MOC
from ci.sigma.selected import SelectedSigma
from ci.space import FCISpace, SCISpace
from tests.test_moc import RawIntegrals
from tests.test_slater_condon import direct_hamiltonian, synthetic


@pytest.mark.parametrize('na,nb,M', [(0, 1, None), (2, 0, None), (1, 1, 0),
                                     (1, 2, None), (2, 2, 0), (2, 2, None)])
@pytest.mark.parametrize('cache', [0, 1024**2])
def test_projection(na, nb, M, cache):
    basis, h, g, _ = synthetic(na, nb, symmetry=M is not None)
    engine = RawIntegrals(basis, h, g)
    f = FCISpace(basis, M=M)
    full = direct_hamiltonian(f, h, g)
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(full))[::2]
    s = SCISpace(basis, M=M, determinants=[f.determinant(i) for i in idx])
    op = SelectedSigma(s, engine, cache_bytes=cache)
    H = full[np.ix_(idx, idx)]
    np.testing.assert_allclose(H, build_ci_hamiltonian(s, engine), atol=2e-13, rtol=0)
    np.testing.assert_allclose(op.diagonal(), H.diagonal(), atol=2e-13, rtol=0)
    actual = op.aslinearoperator() @ np.eye(len(idx))
    np.testing.assert_allclose(actual, H, atol=2e-13, rtol=0)
    np.testing.assert_array_equal(actual.T, actual)
    c = rng.normal(size=len(idx))
    x = np.zeros(len(full))
    x[idx] = c
    np.testing.assert_allclose(op(c), MOC(f, engine)(x)[idx], atol=2e-12, rtol=0)
    root = davidson(op, op.diagonal(), tol=1e-11)
    assert root.converged
    assert root.energies[0] == pytest.approx(np.linalg.eigvalsh(H)[0], abs=1e-11)
    assert op.cached_bytes <= cache


def test_masks_above_64_and_validation():
    basis = SimpleNamespace(n_orbitals=70, spin_values=[1]*70, m_values=[0]*70,
                            result=SimpleNamespace(system=SimpleNamespace(n_alpha=1, n_beta=0)))
    s = SCISpace(basis, determinants=[(1 << 69, 0), (1, 0)])
    engine = SimpleNamespace(basis=basis, one=lambda i, j: float(i+j))
    op = SelectedSigma(s, engine, cache_bytes=12)
    assert op.cached_bytes == 0
    np.testing.assert_allclose(op([2., 1.]), [345., 138.])
    with pytest.raises(ValueError):
        op([np.nan, 0.])
    with pytest.raises(ValueError):
        op([[1], [2]])
    with pytest.raises(TypeError):
        op([1j, 2])
    with pytest.raises(ValueError):
        SelectedSigma(s, engine, cache_bytes=-1)
