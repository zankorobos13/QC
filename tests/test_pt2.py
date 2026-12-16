"""EN correction and coupling interference versus explicit Q/V blocks."""
import numpy as np
import pytest

from ci.pt2 import en_pt2
from ci.selection import accumulate_external
from ci.space import FCISpace, SCISpace
from tests.test_slater_condon import ArrayIntegrals, synthetic, direct_hamiltonian


@pytest.mark.parametrize('M', [None, 0])
@pytest.mark.parametrize('buckets', [1, 4])
def test_partition(M, buckets):
    basis, h, g, _ = synthetic(2, 2, symmetry=M is not None)
    engine = ArrayIntegrals(basis, h, g)
    f = FCISpace(basis, M=M)
    H = direct_hamiltonian(f, h, g)
    V = np.arange(len(H)-1, -1, -2)
    Q = np.setdiff1d(np.arange(len(H)), V)
    s = SCISpace(basis, M=M, determinants=[f.determinant(i) for i in V])
    E, C = np.linalg.eigh(H[np.ix_(V, V)])
    c = C[:, 0]
    v = H[np.ix_(Q, V)] @ c
    got = accumulate_external(s, c, engine)
    assert not set(s).intersection(got)
    np.testing.assert_allclose([got.get(f.determinant(i), 0.) for i in Q], v, atol=1e-13, rtol=0)
    result = en_pt2(s, engine, E[0], c, buckets=buckets)
    gap = E[0]-np.diag(H)[Q]
    assert result.energy_pt2 == pytest.approx(np.sum(v*v/gap), abs=1e-12)
    assert result.residual_norm == pytest.approx(np.linalg.norm(v), abs=1e-12)
    assert result.first_order_norm == pytest.approx(np.linalg.norm(v/gap), abs=1e-12)
    assert result.energy_total == pytest.approx(E[0] + np.sum(v*v/gap), abs=1e-12)


def test_interference_and_poles():
    basis, h, g, _ = synthetic(1, 0)
    h[:] = 0.
    h[4, 0] = h[4, 2] = h[0, 4] = h[2, 4] = 1.
    s = SCISpace(basis, determinants=[(1, 0), (2, 0)])
    engine = ArrayIntegrals(basis, h, g)
    c = np.ones(2)/np.sqrt(2)
    assert en_pt2(s, engine, 0., [c[0], -c[1]]).energy_pt2 == 0.
    with pytest.raises(ArithmeticError, match='intruder'):
        en_pt2(s, engine, 1e-12, c)
    with pytest.raises(ValueError):
        en_pt2(s, engine, 1., 2*c)
    result = en_pt2(s, engine, 1., c, buckets=3)
    assert result.n_positive_denominators == 1
    assert result.energy_pt2 == pytest.approx(2.)
