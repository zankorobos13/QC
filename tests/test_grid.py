import numpy as np
import pytest
from grid.mesh import Grid, GridSettings
from orbitals.solver import solve_one_electron
from grid.mesh import mapping

@pytest.mark.parametrize('kind',['plain','atomic'])
def test_mapping_jacobian(kind):
    t = np.array([0.01, 0.1, 0.4, 0.9])
    x, j = mapping(t, 1.2, 0.3, kind)
    eps = 1e-06
    assert np.allclose(j, (mapping(t + eps, 1.2, 0.3, kind)[0] - mapping(t - eps, 1.2, 0.3, kind)[0]) / (2 * eps), rtol=1e-08)
    assert np.all(j > 0)

def test_runaway_mesh():
    a, b = (Grid(GridSettings(20, 20)), Grid(GridSettings(40, 40)))
    assert a.r.x[0] > b.r.x[0] > 0 and b.r.x[-1] > a.r.x[-1]
    assert b.z.x[-1] > a.z.x[-1] and np.all(b.w > 0)

@pytest.mark.parametrize('m,p',[(0,1),(0,-1),(1,1),(2,-1)])
def test_laplacian_symmetric_positive(m,p):
    g = Grid(GridSettings(12, 13))
    A = g.laplacian(m, p).toarray()
    assert np.max(abs(A - A.T)) < 1e-09
    assert np.linalg.eigvalsh(A)[0] > 0

@pytest.mark.parametrize('Z',[1,2,4])
def test_hydrogen_like(Z):
    g, o = solve_one_electron(Z, grid=GridSettings(60, 60, A_rho=4 / Z, A_z=4 / Z))
    assert abs(o[0].energy + Z * Z / 2) < 0.0003
    assert abs(np.linalg.norm(o[0].q) - 1) < 1e-12
    assert np.linalg.norm(g.hamiltonian(Z, 0, 0, -1) @ o[0].q - o[0].energy * o[0].q) < 1e-08

def test_magnetic_sign_and_diamagnetic():
    g = Grid(GridSettings(12, 12))
    b = 0.7
    h = lambda m, s, B: g.hamiltonian(4, B, m, s)
    assert np.allclose((h(1, -1, b) - h(-1, -1, b)).diagonal(), b)
    assert np.allclose((h(0, 1, b) - h(0, -1, b)).diagonal(), b)
    assert np.allclose((h(0, -1, b) + h(0, 1, b) - 2 * h(0, 1, 0)).diagonal(), b * b * g.rho ** 2 / 4)

def test_odd_parity_2p():
    g, o = solve_one_electron(1, parity=-1, grid=GridSettings(60, 60, A_rho=4, A_z=4))
    assert abs(o[0].energy + 0.125) < 0.0001

def test_invalid_grid():
    with pytest.raises(ValueError):
        GridSettings(2, 2)
