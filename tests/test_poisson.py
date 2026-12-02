import numpy as np
import pytest
from scipy.special import erf
from grid.mesh import Grid, GridSettings
from integrals.poisson import Poisson

@pytest.mark.parametrize('k,p',[(0,1),(0,-1),(1,1),(2,1)])
def test_poisson_discrete_residual(k,p):
    g = Grid(GridSettings(25, 25))
    solver = Poisson(g, False)
    x = g.rho ** k * (g.zz if p == -1 else 1) * np.exp(-g.radius ** 2)
    f = g.laplacian(k, p) @ (x * g.sqrtw) / (2 * g.sqrtw)
    v = solver.solve(f, k, p)
    assert np.linalg.norm((v - x) * g.sqrtw) < 1e-09

@pytest.mark.parametrize('k,p',[(0,1),(0,-1),(1,1),(2,1)])
def test_continuous_manufactured(k,p):
    g = Grid(GridSettings(60, 60))
    solver = Poisson(g, False)
    l = k + (p == -1)
    v = g.rho ** k * (g.zz if p == -1 else 1) * np.exp(-g.radius ** 2)
    f = (2 * l + 3 - 2 * g.radius ** 2) * v
    num = solver.solve(f, k, p)
    err = np.linalg.norm((num - v) * g.sqrtw) / np.linalg.norm(v * g.sqrtw)
    assert err < 0.005

def test_gaussian_reference_and_reciprocity():
    g = Grid(GridSettings(30, 30))
    a = 2.0
    p = Poisson(g, True, a)
    f = 2 * a ** 1.5 / np.sqrt(np.pi) * np.exp(-a * g.radius ** 2)
    v = p.solve(f)
    assert np.max(abs(v - erf(np.sqrt(a) * g.radius) / g.radius)) < 1e-11
    x = np.exp(-g.radius ** 2)
    y = np.exp(-0.4 * g.radius ** 2)
    assert abs(np.dot(g.w * x, p.solve(y)) - np.dot(g.w * y, p.solve(x))) < 1e-10

def test_arbitrary_m_and_odd_reciprocity():
    g = Grid(GridSettings(20, 20))
    p = Poisson(g)
    x = g.rho ** 3 * g.zz * np.exp(-g.radius ** 2)
    y = x * np.exp(-g.radius ** 2)
    assert abs(np.dot(g.w * x, p.solve(y, 3, -1)) - np.dot(g.w * y, p.solve(x, 3, -1))) < 1e-11
