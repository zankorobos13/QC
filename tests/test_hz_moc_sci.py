"""Independent fermion, full string MOC and selected-space comparisons."""
from types import SimpleNamespace

import numpy as np
import pytest

from ci.asci import asci
from ci.davidson import davidson
from ci.hamiltonian import build_ci_hamiltonian
from ci.sigma.hz import HZ
from ci.sigma.moc import MOC
from ci.sigma.selected import SelectedSigma
from ci.sigma.selected_moc import SelectedMOC
from ci.space import FCISpace, SCISpace
from integrals.tensor import IntegralEngine
from tests.test_moc import RawIntegrals
from tests.test_slater_condon import synthetic, direct_hamiltonian


@pytest.mark.parametrize('na,nb,M,interleave', [
    (0, 0, None, True), (1, 0, None, False), (0, 2, None, True),
    (3, 0, None, True), (1, 1, None, False), (2, 1, 0, True),
    (1, 2, -1, True), (2, 2, None, True), (2, 2, 1, False),
    (3, 2, 0, True), (4, 4, None, False), (1, 1, 99, True),
])
@pytest.mark.parametrize('budget', [0, 2**20])
def test_selected_and_full(na, nb, M, interleave, budget, monkeypatch):
    basis, h, g, _ = synthetic(na, nb, symmetry=M is not None, interleave=interleave)
    engine = RawIntegrals(basis, h, g)
    full = FCISpace(basis, M=M)
    ref = direct_hamiltonian(full, h, g)
    rng = np.random.default_rng(42)
    x = rng.normal(size=len(ref))
    # Exercise multiple tiles, including partial end tiles.
    monkeypatch.setattr(HZ, '_tile_size', 2)
    monkeypatch.setattr(SelectedMOC, '_batch', 3)
    hz = HZ(full, engine, cache_bytes=budget)
    moc = MOC(full, engine)
    np.testing.assert_allclose(hz(x), ref @ x, atol=2e-12, rtol=0)
    np.testing.assert_allclose(hz(x), moc(x), atol=2e-12, rtol=0)
    np.testing.assert_allclose(hz.diagonal(), ref.diagonal(), atol=2e-13, rtol=0)
    idx = rng.permutation(len(ref))[::2]
    selected = SCISpace(basis, M=M, determinants=[full.determinant(k) for k in idx])
    H = ref[np.ix_(idx, idx)]
    c = x[idx]
    for cls in (HZ, SelectedMOC):
        op = cls(selected, engine, cache_bytes=budget)
        np.testing.assert_allclose(op.diagonal(), H.diagonal(), atol=2e-13, rtol=0)
        np.testing.assert_allclose(op(c), H @ c, atol=2e-12, rtol=0)
        if len(idx):
            actual = op.aslinearoperator() @ np.eye(len(idx))
            np.testing.assert_allclose(actual, H, atol=2e-13, rtol=0)
            np.testing.assert_allclose(actual, actual.T, atol=2e-13, rtol=0)
            root = davidson(op, op.diagonal(), tol=1e-11)
            assert root.converged
            assert root.energies[0] == pytest.approx(np.linalg.eigvalsh(H)[0], abs=1e-11)
        assert op.cached_bytes <= budget


@pytest.mark.parametrize('cls', [HZ, SelectedMOC])
def test_high_masks_and_mixed_only(cls):
    # The intermediate alpha-only substitution has M=1 and is not selected.
    m = [0]*142
    m[140], m[139] = 1, -1
    basis = SimpleNamespace(n_orbitals=142, spin_values=[1, -1]*71, m_values=m,
                            result=SimpleNamespace(system=SimpleNamespace(n_alpha=1, n_beta=1)))
    space = SCISpace(basis, M=0, determinants=[(1 << 70, 1 << 69), (1, 1)])
    def antisym(p, q, r, s):
        return 2. if {p, r} == {0, 140} and {q, s} == {1, 139} else 0.
    engine = SimpleNamespace(basis=basis, one=lambda i, j: 0., antisym=antisym)
    op = cls(space, engine, cache_bytes=1)
    np.testing.assert_array_equal(op([2., 1.]), [2., 4.])
    assert op.cached_bytes == 0
    with pytest.raises(ValueError):
        cls(space, engine, cache_bytes=-1)
    with pytest.raises(ValueError):
        cls(space, SimpleNamespace(basis=object()))
    with pytest.raises(TypeError):
        op([1j, 1])
    with pytest.raises(ValueError):
        op([1, np.nan])
    with pytest.raises(ValueError):
        op([1])


@pytest.mark.parametrize('method', ['asci', 'nested'])
@pytest.mark.parametrize('backend', ['moc', 'hz'])
def test_sci_no_fci_or_fallback(backend, method, monkeypatch):
    basis, h, g, _ = synthetic(1, 2)
    engine = RawIntegrals(basis, h, g)
    seed = SCISpace(basis, determinants=[(1, 3)], M=0)
    full = FCISpace(basis, M=0)
    H = direct_hamiltonian(full, h, g)

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected fallback or full allocation')

    monkeypatch.setattr(FCISpace, '__init__', forbidden)
    monkeypatch.setattr(IntegralEngine, 'coulomb_tensor', forbidden)
    monkeypatch.setattr(SelectedSigma, '__init__', forbidden)
    # Both the truncated solution and the limit with all determinants.
    for n in (8, len(H)):
        result = asci(seed, engine, sigma=backend, method=method, core_dets=n,
                      target_dets=n, n_add=4, cache_bytes=0, buckets=2)
        assert result.converged
        idx = [full.index(*d) for d in result.space]
        outside = np.setdiff1d(np.arange(len(H)), idx)
        E = np.linalg.eigvalsh(H[np.ix_(idx, idx)])[0]
        v = H[np.ix_(outside, idx)] @ result.coefficients
        E2 = np.sum(v**2 / (E - H.diagonal()[outside]))
        assert result.energy == pytest.approx(E, abs=1e-11)
        assert result.pt2.energy_pt2 == pytest.approx(E2, abs=1e-11)
        if n == len(H):
            assert set(result.space) == set(full)
            assert result.pt2.n_external == 0
    with pytest.raises(ValueError, match='sigma'):
        asci(seed, engine, sigma='missing')


def test_fem_unequal_spin_orbitals():
    from grid.mesh import make_atomic_mesh
    from orbitals.basis import build_orbital_basis
    from orbitals.virtuals import add_correlation_virtuals
    from scf.system import ElectronicSystem, Configuration
    from scf.uhf import run_uhf

    hf = run_uhf(ElectronicSystem(3, 1, 2, B=1.), make_atomic_mesh(16, 16),
                 configuration=Configuration(alpha=[(0, 1, 0)], beta=[(0, 1, 0), (0, 1, 1)]))
    assert hf.converged
    counts = {(0, 1): 2, (-1, 1): 1, (1, 1): 1, (0, -1): 1}
    add_correlation_virtuals(hf, counts, {**counts, (0, -1): 2}, omega=4.)
    basis = build_orbital_basis(hf)
    engine = IntegralEngine(basis)
    f = FCISpace(basis, M=0)
    H = build_ci_hamiltonian(f, engine)
    x = np.random.default_rng(0).normal(size=len(H))
    for op in (MOC(f, engine), HZ(f, engine)):
        np.testing.assert_allclose(op(x), H @ x, atol=1e-10, rtol=0)
    seed = SCISpace(basis, M=0, determinants=[f.reference])
    for name in ('selected', 'MOC', 'HZ'):
        result = asci(seed, engine, sigma=name, core_dets=4, target_dets=10)
        assert result.converged
        idx = [f.index(*d) for d in result.space]
        outside = np.setdiff1d(np.arange(len(H)), idx)
        c = result.coefficients
        np.testing.assert_allclose(H[np.ix_(idx, idx)] @ c, result.energy*c,
                                   rtol=0, atol=1e-9)
        v = H[np.ix_(outside, idx)] @ c
        assert result.pt2.energy_pt2 == pytest.approx(
            np.sum(v**2 / (result.energy - H.diagonal()[outside])), abs=1e-11)


def test_example_reuses_basis_and_fci(monkeypatch, capsys):
    from examples import sci_moc_hz_comparation as example
    from benchmarks import sci_vs_fci

    calls = []
    original = example.add_correlation_virtuals
    dense = sci_vs_fci.build_ci_hamiltonian

    def track_virtuals(*args, **kwargs):
        calls.append('virtuals')
        return original(*args, **kwargs)

    def track_dense(*args, **kwargs):
        calls.append('dense')
        return dense(*args, **kwargs)

    monkeypatch.setattr(example, 'add_correlation_virtuals', track_virtuals)
    monkeypatch.setattr(sci_vs_fci, 'build_ci_hamiltonian', track_dense)
    results = example.main(grid_size=20, target=10, core=5, small=True, verify=True)
    assert calls == ['virtuals', 'dense']
    a, b = results['moc'], results['hz']
    assert a.space.basis is b.space.basis
    assert set(a.space) == set(b.space)
    assert a.pt2.n_external == b.pt2.n_external > 0
    assert a.pt2.energy_total == pytest.approx(b.pt2.energy_total, abs=1e-10)
    text = capsys.readouterr().out
    assert 'Literature -7.458550' in text and 'FCI-MOC - dense' in text


@pytest.mark.parametrize('cls', [SelectedMOC, HZ])
def test_large_orbital_space_small_selection(cls, monkeypatch):
    # No enumeration of the >10^11 combinations of these strings.
    n = 400
    basis = SimpleNamespace(n_orbitals=2*n, spin_values=[1, -1]*n, m_values=[0]*(2*n),
                            result=SimpleNamespace(system=SimpleNamespace(n_alpha=3, n_beta=2)))
    a = (1 << 399) | (1 << 100)
    b = 1 << 180
    dets = [(a | 1, b | 2), (a | 4, b | 8), (a | 8, b | 2), (7, 3)]
    s = SCISpace(basis, M=0, determinants=dets)
    def one(p, q):
        return 1. / (p + q + 1) if p % 2 == q % 2 else 0.
    def antisym(p, q, r, t):
        return one(p, r)*one(q, t) - one(p, t)*one(q, r)
    engine = SimpleNamespace(basis=basis, one=one, antisym=antisym)
    from ci.slater_condon import SlaterCondon
    sc = SlaterCondon(s, engine)
    H = np.array([[sc(d, e) for e in s] for d in s])
    def reject(*args, **kwargs):
        raise AssertionError('unexpected determinant-pair fallback')
    monkeypatch.setattr(SlaterCondon, 'element', reject)
    monkeypatch.setattr(SlaterCondon, 'element_from_excitation', reject)
    op = cls(s, engine, cache_bytes=48)
    np.testing.assert_allclose(op.aslinearoperator() @ np.eye(4), H, atol=1e-14, rtol=0)
    assert op.cached_bytes <= 48
