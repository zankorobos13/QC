"""Checks of the native old-project layout and new orbital/basis interfaces."""
from pathlib import Path

import numpy as np
import pytest

from grid.mesh import make_atomic_mesh, atomic_poisson_map, atomic_poisson_jacobian
from operators.finite_difference import build_laplacian
from operators.hamiltonian import build_hamiltonian
from orbitals.solver import solve_orbitals
from orbitals.basis import build_orbital_basis
from orbitals.evaluate import evaluate_orbital_grid
from integrals.tensor import IntegralEngine, build_coulomb_tensor
from scf.density import build_density
from scf.system import ElectronicSystem
from scf.uhf import run_uhf


def test_no_qc_facade():
    root = Path(__file__).resolve().parents[1]
    assert not (root / 'qc').exists()
    assert run_uhf.__module__ == 'scf.uhf'
    assert IntegralEngine.__module__ == 'integrals.tensor'
    assert make_atomic_mesh.__module__ == 'grid.mesh'


def test_original_system_positional_order():
    system = ElectronicSystem(4, 1, 2)
    assert (system.Z, system.n_alpha, system.n_beta, system.B) == (4, 1, 2, 0)
    assert ElectronicSystem.from_tesla(4, 235050, 1, 2).B == pytest.approx(1.0)
    assert ElectronicSystem(4, np.int64(1), np.int64(2)).n_electrons == 3


def test_native_operators():
    grid = make_atomic_mesh(12, 14)
    assert np.array_equal(grid.laplacian(-1, -1).toarray(),
                          build_laplacian(grid, -1, -1).toarray())
    assert np.array_equal(grid.hamiltonian(4, 1, -1, -1).toarray(),
                          build_hamiltonian(grid, 4, 1, -1, -1).toarray())
    assert np.array_equal(grid.r.physical, atomic_poisson_map(grid.r.mathematical, 1, .3))
    assert np.array_equal(grid.r.jacobian, atomic_poisson_jacobian(grid.r.mathematical, 1, .3))


def test_orbital_sets_and_reflection():
    grid = make_atomic_mesh(20, 20, A_rho=4, A_z=4)
    sets = solve_orbitals(grid, Z=1, m=[0, -1], n_orbitals=[2, 1])
    assert [s.m for s in sets] == [0, -1]
    assert [s.n_orbitals for s in sets] == [2, 1]
    assert all(s.check_orthonormality() and max(s.residual_norms) < 1e-8 for s in sets)
    odd = solve_orbitals(grid, Z=1, m=0, parity=-1)[0].orbitals[0]
    full = evaluate_orbital_grid(grid, odd, full_z=True)
    assert full.shape == (20, 40)
    assert np.array_equal(full[:, :20], -full[:, 20:][:, ::-1])
    u = evaluate_orbital_grid(grid, odd).ravel()
    assert 2 * np.dot(grid.w, u**2) == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError):
        solve_orbitals(grid, Z=1, m=[0.1])


@pytest.fixture(scope='module')
def helium():
    system = ElectronicSystem(2, 1, 1)
    return run_uhf(system, make_atomic_mesh(20, 20, A_rho=2, A_z=2), [0],
                   parity_by_m={0: 'even'}, n_orbitals_alpha=2, n_orbitals_beta=2)


def test_density_integral(helium):
    occupied = {o.sector: o.q[:, None] for o in helium.occupied}
    density = build_density(helium.grid, occupied)
    assert 2 * np.dot(helium.grid.w, density) == pytest.approx(2, abs=1e-10)


def test_canonical_basis_and_tensor(helium):
    basis = build_orbital_basis(helium)
    assert basis.n_orbitals == 4
    assert basis.check_orthonormality(1e-6)
    assert len(basis.occupied_indices) == 2
    engine = IntegralEngine(basis)
    h, g = engine.dense()
    assert h.shape == (4, 4)
    assert np.array_equal(g, build_coulomb_tensor(basis))
    assert engine.determinant_energy() == pytest.approx(helium.energy, abs=1e-8)
    assert np.max(abs(g - g.transpose(2, 3, 0, 1))) < 1e-10
