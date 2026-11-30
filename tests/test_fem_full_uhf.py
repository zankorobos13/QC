import numpy as np
import pytest

from grid.mesh import make_atomic_mesh
from scf.fem_full_uhf import run_uhf_fem_full
from scf.fem_uhf import run_uhf_fem
from scf.system import ElectronicSystem


def _small_mesh(n=10):
    rho, z = make_atomic_mesh(
        n_rho=n, n_z=n,
        A_rho=1.0, A_z=1.0, b=0.5,
        t_rho_max=0.90, t_z_max=0.90,
    )
    return rho.physical, z.physical


def test_full_fem_uhf_matches_direct_occupied_orbital_minimizer():
    """The matrix-free Fock action must reproduce the same FEM functional."""
    rho, z = _small_mesh(10)
    system = ElectronicSystem(Z=4.0, n_alpha=1, n_beta=2, B=0.0)
    common = dict(
        system=system,
        rho_nodes=rho,
        z_nodes=z,
        m_values=np.array([0], dtype=int),
        occupations_alpha={0: 1},
        occupations_beta={0: 2},
        parity_by_m={0: "even"},
        quadrature_order=3,
    )
    full = run_uhf_fem_full(
        **common,
        max_iterations=30,
        energy_tolerance=1e-8,
        density_tolerance=1e-5,
        residual_tolerance=1e-4,
        eigensolver_tolerance=1e-5,
        eigensolver_maxiter=50,
        damping=0.2,
    )
    direct = run_uhf_fem(
        **common,
        max_iterations=80,
        energy_tolerance=1e-8,
        gradient_tolerance=1e-5,
    )

    assert full.converged
    assert direct.converged
    assert full.energy == pytest.approx(direct.energy, abs=2e-7)
    assert full.fem_dimensions[0] == (len(rho) - 1) * (len(z) - 2)
    assert np.allclose(full.orbital_norms_alpha[0], 1.0, atol=2e-10)
    assert np.allclose(full.orbital_norms_beta[0], 1.0, atol=2e-10)


def test_full_fem_uhf_requires_explicit_sector_occupations():
    rho, z = _small_mesh(8)
    system = ElectronicSystem(Z=2.0, n_alpha=1, n_beta=1, B=0.0)
    with pytest.raises(ValueError, match="specify occupations_alpha"):
        run_uhf_fem_full(
            system, rho, z, np.array([0]),
            max_iterations=2, quadrature_order=3,
        )
