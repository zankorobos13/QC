"""Integration of selection, Davidson and full-vector EN-PT2."""
import numpy as np
import pytest

from benchmarks.sci_vs_fci import run
from ci.asci import asci
from ci.selection import select, transfer
from ci.space import FCISpace, SCISpace
from integrals.tensor import IntegralEngine
from tests.test_slater_condon import ArrayIntegrals, synthetic, direct_hamiltonian


def problem():
    basis, h, g, _ = synthetic(1, 2)
    s = SCISpace(basis, determinants=[], M=0)
    return s.with_determinants([s.reference]), ArrayIntegrals(basis, h, g)


@pytest.mark.parametrize('method', ['nested', 'asci'])
def test_full_limit(method):
    seed, engine = problem()
    f = FCISpace(seed.basis, M=0)
    H = direct_hamiltonian(f, engine.h, engine.g)
    r = asci(seed, engine, target_dets=len(H), core_dets=len(H), method=method, n_add=3)
    assert r.converged and set(r.space) == set(f)
    assert r.pt2.energy_pt2 == r.pt2.residual_norm == 0.
    assert r.pt2.min_abs_denominator is None
    assert r.energy == pytest.approx(np.linalg.eigvalsh(H)[0], abs=1e-11)
    assert np.linalg.norm(r.coefficients) == pytest.approx(1., abs=1e-12)
    if method == 'nested':
        assert np.all(np.diff([s.energy for s in r.history]) <= 1e-11)


def test_no_fci_or_tensor(monkeypatch):
    s, engine = problem()

    def forbidden(*args, **kwargs):
        raise AssertionError('FCI or dense tensor called')

    monkeypatch.setattr(FCISpace, '__init__', forbidden)
    monkeypatch.setattr(IntegralEngine, 'coulomb_tensor', forbidden)
    lhs = asci(s, engine, target_dets=8, core_dets=3)
    rhs = asci(s, engine, target_dets=8, core_dets=3, buckets=4, cache_bytes=0)
    assert set(lhs.space) == set(rhs.space)
    assert lhs.pt2.energy_total == pytest.approx(rhs.pt2.energy_total, abs=1e-11)


def test_core_ranking_and_full_pt2():
    s, engine = problem()
    f = FCISpace(s.basis, M=0)
    H = direct_hamiltonian(f, engine.h, engine.g)
    dets = list(f)[:6]
    c = np.array([.1, .2, .8, -.5, .15, .12])
    c /= np.linalg.norm(c)
    V = s.with_determinants(dets)
    energy = -10.
    scores = (H[:, [2, 3]] @ c[[2, 3]])/(energy - H.diagonal())
    scores[[2, 3]] = c[[2, 3]]
    selected = select(V, engine, energy, c, method='asci', target_dets=8,
                      core_dets=2, n_add=1, min_gap=1e-10)
    assert selected == [f.determinant(i) for i in np.argsort(-abs(scores))[:8]]
    r = asci(s, engine, target_dets=8, core_dets=2)
    idx = [f.index(*a) for a in r.space]
    q = np.setdiff1d(np.arange(len(H)), idx)
    v = H[np.ix_(q, idx)] @ r.coefficients
    assert r.pt2.energy_pt2 == pytest.approx(np.sum(v**2/(r.energy-H.diagonal()[q])), abs=1e-11)


def test_transfer_and_stop():
    s, engine = problem()
    a, b, d = list(FCISpace(s.basis))[:3]
    x = s.with_determinants([a, b])
    y = s.with_determinants([b, d, a])
    np.testing.assert_array_equal(transfer(x, [2., 1.], y), [1., 0., 2.])
    result = asci(s, engine, max_iterations=1, target_dets=4)
    assert not result.converged and result.space is s
    assert result.pt2.n_external > 0
    with pytest.raises(ValueError):
        asci(s.with_determinants([]), engine)
    with pytest.raises(ValueError):
        asci(s, engine, core_dets=0)
    with pytest.raises(ValueError):
        asci(x, engine, target_dets=1)


@pytest.mark.parametrize('atom,profile', [('he-triplet', 'small'), ('he', 'small'),
                                         ('li', 'confined'), ('be-plus', 'confined')])
def test_atomic_fci(atom, profile):
    row = run(atom, 1., 20, profile, target=10, core=5, verify=True)
    check = row['validation']
    assert check['var_minus_fci'] >= -1e-9
    assert abs(check['moc_minus_dense']) < 1e-9
    assert abs(check['selected_minus_dense_block']) < 1e-9
    assert abs(check['pt2_minus_dense_formula']) < 1e-9
    assert row['pt2']['n_external'] > 0


def test_atomic_fem_full_sector():
    report = run('he-triplet', 1., 20, 'small', target=100, core=100,
                 verify=True, method='nested')
    assert report['stop_reason'] == 'stationary'
    assert report['n_selected'] == report['validation']['n_fci_even']
    assert abs(report['validation']['var_minus_fci']) < 1e-10
    assert report['pt2']['energy_pt2'] == 0.


def test_ranking_ties():
    basis, h, g, _ = synthetic(1, 0)
    h[:] = np.eye(len(h))
    h[0, 0] = 0.
    h[0, 2] = h[2, 0] = h[0, 4] = h[4, 0] = 0.1
    s = SCISpace(basis, determinants=[(1, 0)])
    for method in ('asci', 'nested'):
        assert select(s, ArrayIntegrals(basis, h, g), 0., [1.], method=method,
                      target_dets=2, core_dets=1, n_add=1, min_gap=1e-10,
                      buckets=3) == [(1, 0), (2, 0)]


def test_fem_profiles_are_nested():
    from benchmarks.sci_vs_fci import virtual_counts

    previous = {}
    for size in (122, 188, 254):
        counts = virtual_counts(f'fem{size}')
        assert sum(counts.values()) == size
        assert all(counts[m, p] == counts[-m, p] for m, p in counts)
        assert all(counts[key] >= n for key, n in previous.items())
        previous = counts


def test_fem_benchmark_reuses_virtual_solver(monkeypatch):
    from benchmarks import sci_vs_fci
    from orbitals.virtuals import add_correlation_virtuals

    calls = []

    def record(hf, alpha, beta, *, omega):
        calls.append((alpha, beta, omega))
        return add_correlation_virtuals(hf, alpha, beta, omega=omega)

    monkeypatch.setattr(sci_vs_fci, 'add_correlation_virtuals', record)
    report = run('he-triplet', 1., 20, 'small', 10, 5, omega=1.5)
    assert calls == [({}, sci_vs_fci.virtual_counts('small'), 1.5)]
    assert report['omega'] == 1.5
    assert report['spin_orbitals'] == 2 + report['virtuals_per_active_spin']
