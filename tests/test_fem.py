"""Specific checks for the mass-lumped spectral-element backend."""
import numpy as np
import pytest
from grid.mesh import Grid, GridSettings
from operators.fem import boundary_shapes, cardinal
from operators.finite_difference import build_fd_laplacian
from orbitals.solver import solve_one_electron


@pytest.mark.parametrize('order', [2, 4])
@pytest.mark.parametrize('n', [6, 7, 12, 13, 30, 80])
def test_fem_nodes_and_positive_mass(order, n):
    grid = Grid(GridSettings(n, n, order=order))
    for axis in (grid.r, grid.z):
        assert len(axis.x) == n
        assert np.all(np.diff(axis.x) > 0)
        assert np.all(axis.w > 0)
        assert 0 < axis.x[0] < axis.x[-1] < axis.faces[-1]
        for left, right, idx, nodes, first in axis.elements:
            polys = boundary_shapes(nodes, 1) if first else cardinal(nodes)
            assert np.allclose([p(nodes) for p in polys], np.eye(len(nodes)), atol=1e-11)
            if first:
                assert np.allclose([p(0) for p in polys], 0)


def test_fdm_dispatch_preserves_backend():
    g = Grid(GridSettings(12, 14, method='fdm'))
    assert np.array_equal(g.laplacian(1, -1).toarray(), build_fd_laplacian(g, 1, -1).toarray())
    assert not hasattr(g.r, 'elements')


def test_fem_nuclear_singularity_and_refinement():
    # Z=4 hydrogenic ground state: exact energy -8 Ha.
    energies = []
    for n in (40, 80):
        g, o = solve_one_electron(4, grid=GridSettings(n, n))
        energies.append(o[0].energy)
    assert abs(energies[-1] + 8) < abs(energies[0] + 8)
    assert abs(energies[-1] + 8) < 1.1e-5
