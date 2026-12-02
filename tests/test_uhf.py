import numpy as np
import pytest
from scf.system import ElectronicSystem, Configuration, BE_PLUS
from grid.mesh import GridSettings
from scf.uhf import run_uhf
from integrals.tensor import IntegralEngine
from grid.extrapolation import richardson
from scf.search import search_ground_state
from orbitals.evaluate import save_orbitals
from scf.sequence import run_sequence
from scf.fock import Fock
from scf.fock import Fock

@pytest.fixture(scope='module')
def be():
    return run_uhf(ElectronicSystem(Z=4, B=1, n_alpha=1, n_beta=2), configuration=BE_PLUS['1s2_2p-1'], grid=GridSettings(30, 30))

def test_one_electron_self_interaction():
    s = ElectronicSystem(Z=2, B=1, n_alpha=0, n_beta=1)
    c = Configuration((), ((0, 1, 0),))
    r = run_uhf(s, configuration=c, grid=GridSettings(25, 25))
    g = r.grid
    o = r.occupied[0]
    f = Fock(s, g, r.poisson, {o.sector: o.q[:, None]})
    assert np.linalg.norm(f.apply(o.sector, o.q) - g.hamiltonian(2, 1, 0, -1) @ o.q) < 1e-10
    assert r.converged

def test_helium():
    r = run_uhf(ElectronicSystem(Z=2, B=0, n_alpha=1, n_beta=1), configuration=Configuration(((0, 1, 0),), ((0, 1, 0),)), grid=GridSettings(50, 50, A_rho=2, A_z=2))
    assert r.converged
    assert abs(r.total_energy + 2.8616799956) < 0.0005

def test_be_occupied(be):
    assert be.converged and be.residual < 2e-07
    assert len(be.occupied) == 3 and be.configuration.M == -1
    assert abs(be.total_energy + 14.70591) < 0.005
    assert abs(IntegralEngine(be).determinant_energy() - be.total_energy) < 1e-09

def test_fock_hermitian_and_ace(be):
    C = {o.sector: o.q[:, None] for o in be.occupied}
    f = Fock(be.system, be.grid, be.poisson, C)
    s = be.occupied[0].sector
    x = np.random.default_rng(42).normal(size=(be.grid.size, 2))
    y = f.apply(s, x)
    assert np.max(abs(x.T @ y - y.T @ x)) < 1e-08
    W, sign = f.compressed(s, x)
    assert np.linalg.norm(W @ (sign[:, None] * (W.T @ x)) + f.exchange(s, x)) < 1e-08

def test_integrals_rules(be):
    i = IntegralEngine(be)
    a, b, c = range(3)
    assert i.two(a, b, b, a) == 0
    assert i.two(b, c, b, c) > 0
    assert i.two(b, c, b, c) == pytest.approx(i.two(c, b, c, b), abs=1e-11)
    assert i.two(b, c, c, b) == pytest.approx(i.two(c, b, b, c), abs=1e-11)
    assert i.two(b, b, c, c) == 0

def test_virtuals_and_ci_export(tmp_path):
    c = Configuration(((0, 1, 0),), ((0, 1, 0),))
    r = run_uhf(ElectronicSystem(Z=2, B=0, n_alpha=1, n_beta=1), configuration=c, grid=GridSettings(20, 20, A_rho=2, A_z=2), n_orbitals_alpha=2, n_orbitals_beta=2, virtual_sectors=[(0, 1), (0, -1)])
    assert len(r.orbitals) == 4
    f = Fock(r.system, r.grid, r.poisson, {o.sector: o.q[:, None] for o in r.occupied})
    for o in r.orbitals:
        assert np.linalg.norm(f.apply(o.sector, o.q) - o.energy * o.q) < 1e-06
    eng = IntegralEngine(r)
    assert abs(eng.determinant_energy() - r.total_energy) < 1e-09
    eng.export(tmp_path / 'ci.npz')
    save_orbitals(r, tmp_path / 'orbitals.npz')
    data = np.load(tmp_path / 'ci.npz')
    assert data['g'].shape == (4, 4, 4, 4)

def test_search():
    c = [Configuration((), ((0, 1, 0),)), Configuration((), ((-1, 1, 0),))]
    r = search_ground_state(1, 1, c, grid=GridSettings(16, 16))
    assert len(r.results) == 2 and (not r.failures)
    assert r.best.configuration == c[0]

def test_configuration_validation():
    with pytest.raises(ValueError):
        Configuration(((0, 1, 0), (0, 1, 0)), ()).occupations()
    with pytest.raises(ValueError):
        Configuration().validate(ElectronicSystem(Z=1, B=0, n_alpha=0, n_beta=1))

def test_richardson():
    n = np.array([20, 40, 80])
    e = -14 + 1 / n.astype(float) ** 2 + 5 / n.astype(float) ** 3
    assert abs(richardson(n, e).energy + 14) < 1e-12

def test_refine_interpolation():
    c = Configuration((), ((0, 1, 0),))
    s = ElectronicSystem(Z=1, B=0, n_alpha=0, n_beta=1)
    r, e = run_sequence(s, c, (16, 24, 32), GridSettings(32, 32, A_rho=4, A_z=4))
    assert all((x.converged for x in r))
    assert abs(e.energy + 0.5) < 0.0001

def test_search_all_spin_sectors():
    r = search_ground_state(1, 1, n_electrons=1, m_values=(0,), parities=(1,), roots=1, grid=GridSettings(14, 14))
    assert len(r.results) == 2 and r.best.configuration.Sz == -0.5
