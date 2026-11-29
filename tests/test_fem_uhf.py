import numpy as np
import pytest

from grid.mesh import make_atomic_mesh
from orbitals.solver import solve_orbitals
from scf.fem_uhf import run_uhf_fem
from scf.system import ElectronicSystem


def _mesh(n=8):
    rho, z = make_atomic_mesh(
        n_rho=n,
        n_z=n,
        A_rho=1.0,
        A_z=1.0,
        b=0.5,
        t_rho_max=0.90,
        t_z_max=0.90,
    )
    return rho.physical, z.physical


def test_fem_uhf_one_electron_has_no_self_interaction():
    rho, z = _mesh(8)
    system = ElectronicSystem(Z=1.0, n_alpha=1, n_beta=0, B=0.0)

    result = run_uhf_fem(
        system=system,
        rho_nodes=rho,
        z_nodes=z,
        m_values=np.array([0], dtype=int),
        quadrature_order=4,
        max_iterations=30,
        gradient_tolerance=1e-8,
        energy_tolerance=1e-11,
    )

    one_electron = solve_orbitals(
        rho_nodes=rho,
        z_nodes=z,
        Z=1.0,
        B=0.0,
        m=np.array([0], dtype=int),
        n_orbitals=np.array([1], dtype=int),
        quadrature_order=4,
    )[0].energies[0]

    assert result.energy == pytest.approx(one_electron, abs=2e-8)
    assert result.density_beta.max() == 0.0
    assert result.occupations_alpha == {0: 1}
    assert result.occupations_beta == {0: 0}


def test_fem_uhf_uses_only_requested_sector_occupations():
    rho, z = _mesh(8)
    system = ElectronicSystem(Z=2.0, n_alpha=1, n_beta=1, B=0.0)

    result = run_uhf_fem(
        system=system,
        rho_nodes=rho,
        z_nodes=z,
        m_values=np.array([0, 1], dtype=int),
        occupations_alpha={0: 1, 1: 0},
        occupations_beta={0: 0, 1: 1},
        quadrature_order=4,
        max_iterations=3,
        gradient_tolerance=1e-30,
    )

    assert result.occupations_alpha == {0: 1, 1: 0}
    assert result.occupations_beta == {0: 0, 1: 1}
    assert result.coefficients_alpha[0].shape[1] == 1
    assert result.coefficients_beta[1].shape[1] == 1
    assert np.isfinite(result.energy)
    assert np.all(np.diff(result.energy_history) <= 1e-10)


def test_fem_uhf_rejects_wrong_occupation_sum():
    rho, z = _mesh(8)
    system = ElectronicSystem(Z=2.0, n_alpha=1, n_beta=1, B=0.0)
    with pytest.raises(ValueError, match="sum to"):
        run_uhf_fem(
            system=system,
            rho_nodes=rho,
            z_nodes=z,
            m_values=np.array([0], dtype=int),
            occupations_alpha={0: 0},
            quadrature_order=4,
            max_iterations=2,
        )


def test_fem_uhf_analytic_orbital_gradient_matches_finite_difference():
    from scipy.sparse.linalg import splu
    import scf.fem_uhf as fem_uhf
    from operators.fem import assemble_fem_matrices

    rho, z = _mesh(6)
    T, S, V, free = assemble_fem_matrices(
        rho, z, Z=2.0, B=0.0, m=0, spin=0.0, quadrature_order=3
    )
    H = (T + V).tocsc()
    energies, C = fem_uhf._solve_one_electron(
        H, S, n_roots=1, sigma=-2.4, tol=1e-10,
        maxiter=2000, ncv=None,
    )
    sector = fem_uhf._Sector(
        m=0, T=T, S=S, H0=H, H_alpha=H, H_beta=H,
        free_indices=free, s_lu=splu(S.tocsc()),
        preconditioner_lu=splu((T + 2.0 * S).tocsc()),
        initial_energies=energies, initial_coefficients=C,
    )

    C_alpha = {0: C.copy()}
    C_beta = {0: C.copy()}
    sectors = {0: sector}
    evaluation = fem_uhf._evaluate_state(
        C_alpha, C_beta, sectors, rho, z, quadrature_order=3
    )

    rng = np.random.default_rng(7)
    direction = rng.normal(size=C.shape).astype(np.complex128)
    direction -= C @ (C.conj().T @ (S @ direction))
    direction /= np.sqrt(np.trace(direction.conj().T @ (S @ direction)).real)

    analytic = 2.0 * (
        np.trace(direction.conj().T @ evaluation.fock_action_alpha[0]).real
        + np.trace(direction.conj().T @ evaluation.fock_action_beta[0]).real
    )

    step = 1e-4
    C_plus = fem_uhf._orthonormalize(C + step * direction, S)
    C_minus = fem_uhf._orthonormalize(C - step * direction, S)
    E_plus = fem_uhf._evaluate_state(
        {0: C_plus}, {0: C_plus}, sectors, rho, z, 3
    ).energy
    E_minus = fem_uhf._evaluate_state(
        {0: C_minus}, {0: C_minus}, sectors, rho, z, 3
    ).energy
    numerical = (E_plus - E_minus) / (2.0 * step)

    assert numerical == pytest.approx(analytic, rel=2e-5, abs=2e-7)


def test_fem_uhf_supports_one_explicit_and_one_automatic_occupation_map():
    rho, z = _mesh(8)
    system = ElectronicSystem(Z=2.0, n_alpha=1, n_beta=2, B=0.0)

    result = run_uhf_fem(
        system=system,
        rho_nodes=rho,
        z_nodes=z,
        m_values=np.array([0, 1], dtype=int),
        occupations_alpha={0: 1, 1: 0},
        occupations_beta=None,
        quadrature_order=4,
        max_iterations=2,
        gradient_tolerance=1e-30,
    )

    assert result.occupations_alpha == {0: 1, 1: 0}
    assert sum(result.occupations_beta.values()) == 2


def test_fem_uhf_builds_requested_occupied_and_virtual_orbitals():
    rho, z = _mesh(8)
    system = ElectronicSystem(Z=2.0, n_alpha=1, n_beta=1, B=0.0)

    result = run_uhf_fem(
        system=system,
        rho_nodes=rho,
        z_nodes=z,
        m_values=np.array([0], dtype=int),
        n_orbitals_alpha=3,
        n_orbitals_beta=2,
        quadrature_order=4,
        max_iterations=80,
        gradient_tolerance=1e-5,
    )

    assert result.coefficients_alpha[0].shape[1] == 3
    assert result.coefficients_beta[0].shape[1] == 2
    assert result.orbitals_alpha[0].shape[0] == 3
    assert result.orbitals_beta[0].shape[0] == 2
    assert result.orbital_counts_alpha == {0: 3}
    assert result.orbital_counts_beta == {0: 2}
    assert result.fock_alpha[0].shape == (3, 3)
    assert result.fock_beta[0].shape == (2, 2)

    # The complete occupied+virtual sets remain S-orthonormal.
    from operators.fem import assemble_fem_matrices
    _, S, _, _ = assemble_fem_matrices(
        rho, z, Z=2.0, B=0.0, m=0, spin=0.0, quadrature_order=4
    )
    for C in (result.coefficients_alpha[0], result.coefficients_beta[0]):
        assert np.allclose(C.conj().T @ (S @ C), np.eye(C.shape[1]), atol=2e-9)


def test_fem_uhf_rejects_orbital_space_smaller_than_electron_count():
    rho, z = _mesh(8)
    system = ElectronicSystem(Z=2.0, n_alpha=2, n_beta=1, B=0.0)
    with pytest.raises(ValueError, match="at least its electron count"):
        run_uhf_fem(
            system=system,
            rho_nodes=rho,
            z_nodes=z,
            m_values=np.array([0], dtype=int),
            n_orbitals_alpha=1,
            n_orbitals_beta=1,
            quadrature_order=4,
            max_iterations=2,
        )


def test_z_parity_filter_selects_even_2s_and_excludes_odd_2pz():
    import scf.fem_uhf as fem_uhf
    from operators.fem import assemble_fem_matrices

    rho, z = _mesh(10)
    T, S, V, free = assemble_fem_matrices(
        rho, z, Z=4.0, B=0.0, m=0, spin=0.0, quadrature_order=4
    )
    H = (T + V).tocsc()
    energies, coefficients = fem_uhf._solve_one_electron(
        H, S, n_roots=8, sigma=-9.6, tol=1e-10,
        maxiter=2000, ncv=None,
    )

    even_e, even_c = fem_uhf._filter_z_parity(
        energies, coefficients, free, len(rho), len(z), parity=1
    )
    odd_e, odd_c = fem_uhf._filter_z_parity(
        energies, coefficients, free, len(rho), len(z), parity=-1
    )

    assert len(even_e) >= 2
    assert len(odd_e) >= 1
    # The lowest odd m=0 state is the 2p_z-like state. The 2s-like
    # occupied state must be the second even state, not the second root
    # of the unrestricted spectrum.
    assert even_e[1] > even_e[0]
    for C, parity in ((even_c, 1), (odd_c, -1)):
        for vector in C.T:
            psi = fem_uhf._restore_grid(vector, free, len(rho), len(z))
            defect = np.linalg.norm(psi - parity * psi[:, ::-1]) / np.linalg.norm(psi)
            assert defect < 1e-7
