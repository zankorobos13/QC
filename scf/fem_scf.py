"""Conventional Roothaan UHF-SCF in a finite FEM orbital basis.

The FEM discretization is used to generate an orthonormal one-electron
orbital basis. Two-electron integrals are then evaluated with the existing
Poisson FEM machinery and the usual matrix UHF equations are solved with
Pulay DIIS.

This is intentionally independent of ``run_uhf_fem`` (direct occupied-
orbital minimization), so the two methods can be compared.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh

from operators.fem import assemble_fem_matrices
from orbitals.solver import OrbitalSet
from orbitals.basis import build_orbital_basis
from integrals.tensor_fast import build_coulomb_tensor_fast
from scf.fock import build_fock_matrices
from scf.energy import calculate_electronic_energy


@dataclass
class FEMUHFSCFResult:
    energy: float
    converged: bool
    iterations: int
    density_error: float
    commutator_norm: float
    energy_history: np.ndarray
    coefficients_alpha: np.ndarray
    coefficients_beta: np.ndarray
    orbital_energies_alpha: np.ndarray
    orbital_energies_beta: np.ndarray
    density_alpha: np.ndarray
    density_beta: np.ndarray
    fock_alpha: np.ndarray
    fock_beta: np.ndarray
    orbital_basis: object
    orbital_sets: list
    coulomb_tensor: np.ndarray
    fem_coefficients_alpha: Dict[int, np.ndarray]
    fem_coefficients_beta: Dict[int, np.ndarray]
    orbital_norms_alpha: Dict[int, np.ndarray]
    orbital_norms_beta: Dict[int, np.ndarray]


def _restore_full(c, free, nr, nz):
    full = np.zeros(nr * nz, dtype=np.complex128)
    full[free] = c
    return full.reshape(nr, nz)


def _s_orthonormalize(C, S):
    gram = C.conj().T @ (S @ C)
    gram = 0.5 * (gram + gram.conj().T)
    values, vectors = np.linalg.eigh(gram)
    if np.min(values) <= 1e-12:
        raise np.linalg.LinAlgError("FEM orbital set is linearly dependent")
    return C @ ((vectors / np.sqrt(values)) @ vectors.conj().T)


def _solve_sector(rho, z, system, m, n_orbitals, quadrature_order,
                  parity, eigensolver_tolerance):
    T, S, V, free = assemble_fem_matrices(
        rho, z, system.Z, system.B, int(m), spin=0.0,
        quadrature_order=quadrature_order,
    )
    H = (T + V).tocsc()
    n_fem = H.shape[0]
    if n_orbitals > n_fem:
        raise ValueError(f"Requested {n_orbitals} orbitals for m={m}, but only {n_fem} FEM functions exist")

    if parity is None:
        n_roots = n_orbitals
    else:
        # Even and odd states interleave. Oversample before parity selection.
        n_roots = min(n_fem - 1, max(2 * n_orbitals + 8, 24))

    sigma = -0.6 * system.Z**2 - 0.5 * system.B * int(m)
    if n_roots >= n_fem - 1:
        eps, C = eigh(H.toarray(), S.toarray(), subset_by_index=(0, n_roots - 1), driver="gvx")
    else:
        eps, C = eigsh(
            H, k=n_roots, M=S, sigma=sigma, which="LM",
            tol=eigensolver_tolerance,
            maxiter=max(2000, 20 * n_fem),
            ncv=min(n_fem, max(2 * n_roots + 8, 32)),
        )
    order = np.argsort(eps)
    eps = np.asarray(eps[order], dtype=float)
    C = np.asarray(C[:, order], dtype=np.complex128)

    if parity is not None:
        kept_e, kept_c = [], []
        for e, c in zip(eps, C.T):
            psi = _restore_full(c, free, len(rho), len(z))
            reflected = psi[:, ::-1].ravel()[free]
            defect = c - parity * reflected
            denom = float(np.vdot(c, S @ c).real)
            err = np.sqrt(max(float(np.vdot(defect, S @ defect).real), 0.0) / denom)
            if err < 1e-7:
                kept_e.append(float(e))
                kept_c.append(c)
        if len(kept_c) < n_orbitals:
            raise RuntimeError(
                f"Only {len(kept_c)} states with requested parity found for m={m}; "
                f"need {n_orbitals}. Increase the oversampling root count."
            )
        eps = np.asarray(kept_e[:n_orbitals])
        C = np.column_stack(kept_c[:n_orbitals])
    else:
        eps = eps[:n_orbitals]
        C = C[:, :n_orbitals]

    C = _s_orthonormalize(C, S)
    residuals = H @ C - (S @ C) * eps[None, :]
    return OrbitalSet(
        m=int(m), energies=eps, coefficients=C,
        overlap=S, hamiltonian=H, kinetic=T, potential=V,
        free_indices=free,
        residual_norms=np.linalg.norm(residuals, axis=0),
    )


def _density_from_occupied(C, nocc):
    Co = C[:, :nocc]
    D = Co @ Co.conj().T
    return 0.5 * (D + D.conj().T)


def _diagonalize_with_occupations(F, basis, n_electrons, occupation_map):
    """Diagonalize each m block; place occupied MOs before virtual MOs."""
    candidates = []
    block_data = {}
    for m, indices in basis.sector_indices.items():
        block = F[np.ix_(indices, indices)]
        eps, U = np.linalg.eigh(0.5 * (block + block.conj().T))
        block_data[int(m)] = (indices, eps, U)
        for j, e in enumerate(eps):
            candidates.append((float(e), int(m), int(j)))

    if occupation_map is None:
        if n_electrons > len(candidates):
            raise ValueError("Not enough orbitals for requested electron count")
        occupied_keys = {(m, j) for _, m, j in sorted(candidates)[:n_electrons]}
    else:
        unknown = set(occupation_map) - set(block_data)
        if unknown:
            raise ValueError(f"Occupation map contains unavailable m sectors: {sorted(unknown)}")
        if sum(int(v) for v in occupation_map.values()) != n_electrons:
            raise ValueError("Occupation map must sum to the spin electron count")
        occupied_keys = set()
        for m, (_, eps, _) in block_data.items():
            nocc = int(occupation_map.get(m, 0))
            if nocc < 0 or nocc > len(eps):
                raise ValueError(f"Invalid occupation {nocc} for m={m}")
            occupied_keys.update((m, j) for j in range(nocc))

    occupied, virtual = [], []
    for _, m, j in sorted(candidates):
        indices, eps, U = block_data[m]
        vector = np.zeros(basis.n_orbitals, dtype=np.complex128)
        vector[indices] = U[:, j]
        item = (float(eps[j]), vector)
        (occupied if (m, j) in occupied_keys else virtual).append(item)

    ordered = occupied + virtual
    C = np.column_stack([item[1] for item in ordered])
    energies = np.asarray([item[0] for item in ordered], dtype=float)
    return energies, C


def _density_error(Dnew, Dold):
    return float(np.linalg.norm(Dnew - Dold) / max(np.sqrt(Dnew.shape[0]), 1.0))


def _commutator(F, D):
    # The SCF residual is anti-Hermitian for Hermitian F and D.
    # Do not symmetrize it: (R + R^dagger)/2 would be identically zero.
    return F @ D - D @ F


def _diis_extrapolate(history, fock_a, fock_b, error_a, error_b, max_space):
    history.append((fock_a.copy(), fock_b.copy(), error_a.copy(), error_b.copy()))
    if len(history) > max_space:
        history.pop(0)
    if len(history) < 2:
        return fock_a, fock_b

    n = len(history)
    B = np.empty((n + 1, n + 1), dtype=float)
    B[:n, :n] = 0.0
    for i in range(n):
        for j in range(n):
            B[i, j] = float(
                np.vdot(history[i][2], history[j][2]).real
                + np.vdot(history[i][3], history[j][3]).real
            )
    B[:n, n] = -1.0
    B[n, :n] = -1.0
    B[n, n] = 0.0
    rhs = np.zeros(n + 1, dtype=float)
    rhs[n] = -1.0
    try:
        coeff = np.linalg.solve(B, rhs)[:n]
    except np.linalg.LinAlgError:
        return fock_a, fock_b
    if not np.all(np.isfinite(coeff)) or np.max(np.abs(coeff)) > 1e4:
        return fock_a, fock_b
    Fa = sum(c * item[0] for c, item in zip(coeff, history))
    Fb = sum(c * item[1] for c, item in zip(coeff, history))
    return 0.5 * (Fa + Fa.conj().T), 0.5 * (Fb + Fb.conj().T)


def _fem_coefficients(C_mo, basis, orbital_sets):
    output, norms = {}, {}
    for orbital_set in orbital_sets:
        m = orbital_set.m
        idx = basis.sector_indices[m]
        # Columns belonging to this m sector; all other columns are zero there.
        mask = np.linalg.norm(C_mo[idx, :], axis=0) > 1e-9
        C_sector = C_mo[np.ix_(idx, np.flatnonzero(mask))]
        C_fem = orbital_set.coefficients @ C_sector
        output[m] = C_fem
        metric = C_fem.conj().T @ (orbital_set.overlap @ C_fem)
        norms[m] = np.real(np.diag(metric))
    return output, norms


def run_uhf_fem_scf(
    system,
    rho_nodes,
    z_nodes,
    m_values,
    n_orbitals_by_m,
    occupations_alpha=None,
    occupations_beta=None,
    parity_by_m=None,
    quadrature_order=8,
    max_iterations=100,
    energy_tolerance=1e-10,
    density_tolerance=1e-8,
    commutator_tolerance=1e-7,
    diis_size=8,
    damping=0.0,
    eigensolver_tolerance=1e-10,
    verbose=False,
):
    """Run conventional UHF-SCF using a finite set of FEM orbitals.

    ``n_orbitals_by_m`` is a mapping such as ``{0: 12}``. The optional
    occupation maps fix the number of alpha/beta electrons in each m sector.
    Parity filtering is applied to the one-electron FEM orbitals before the
    two-electron integrals are constructed.
    """
    rho = np.asarray(rho_nodes, dtype=float)
    z = np.asarray(z_nodes, dtype=float)
    raw_m = np.asarray(m_values)
    if raw_m.ndim != 1 or raw_m.size == 0 or not np.issubdtype(raw_m.dtype, np.integer):
        raise ValueError("m_values must be a non-empty one-dimensional integer array")
    m_values = [int(m) for m in raw_m.tolist()]
    if len(set(m_values)) != len(m_values):
        raise ValueError("m_values must be unique")
    n_orbitals_by_m = {int(k): int(v) for k, v in n_orbitals_by_m.items()}
    if set(n_orbitals_by_m) != set(m_values):
        raise ValueError("n_orbitals_by_m must specify exactly the requested m sectors")
    if any(v < 1 for v in n_orbitals_by_m.values()):
        raise ValueError("Every requested m sector must contain at least one orbital")
    if parity_by_m:
        unknown = set(int(k) for k in parity_by_m) - set(m_values)
        if unknown:
            raise ValueError(f"parity_by_m contains unavailable m sectors: {sorted(unknown)}")
        if not np.allclose(z, -z[::-1], atol=1e-10, rtol=0.0):
            raise ValueError("Parity filtering requires a z-symmetric mesh")
    if quadrature_order < 1 or max_iterations < 1:
        raise ValueError("quadrature_order and max_iterations must be positive")
    if not 0.0 <= damping < 1.0:
        raise ValueError("damping must lie in [0, 1)")
    if diis_size < 2:
        raise ValueError("diis_size must be at least 2")

    orbital_sets = []
    for m in m_values:
        parity_value = None if not parity_by_m else parity_by_m.get(m)
        if parity_value is None:
            parity = None
        elif isinstance(parity_value, str):
            value = parity_value.lower()
            if value not in ("even", "odd"):
                raise ValueError("Parity must be 'even', 'odd', +1 or -1")
            parity = 1 if value == "even" else -1
        elif parity_value in (1, -1):
            parity = int(parity_value)
        else:
            raise ValueError("Parity must be 'even', 'odd', +1 or -1")
        orbital_sets.append(_solve_sector(
            rho, z, system, m, int(n_orbitals_by_m[m]),
            quadrature_order, parity, eigensolver_tolerance,
        ))

    basis = build_orbital_basis(orbital_sets)
    psi, _ = basis.get_orbitals_psi(rho, z)
    g = build_coulomb_tensor_fast(
        basis, psi, rho, z, quadrature_order=quadrature_order,
    )
    h_alpha, h_beta = system.get_one_electron_matrices(basis)

    # Initial guess: one-electron eigenvectors, selected by requested sector occupations.
    eps_a, C_a = _diagonalize_with_occupations(
        h_alpha, basis, system.n_alpha, occupations_alpha
    )
    eps_b, C_b = _diagonalize_with_occupations(
        h_beta, basis, system.n_beta, occupations_beta
    )
    D_a = _density_from_occupied(C_a, system.n_alpha)
    D_b = _density_from_occupied(C_b, system.n_beta)

    diis_history = []
    energy_history = []
    previous_energy = None
    converged = False
    density_err = np.inf
    comm_norm = np.inf
    F_a, F_b = h_alpha.copy(), h_beta.copy()

    for iteration in range(1, max_iterations + 1):
        F_a_raw, F_b_raw, *_ = build_fock_matrices(h_alpha, h_beta, g, D_a, D_b)
        R_a = _commutator(F_a_raw, D_a)
        R_b = _commutator(F_b_raw, D_b)
        F_a, F_b = _diis_extrapolate(
            diis_history, F_a_raw, F_b_raw, R_a, R_b, diis_size
        )

        eps_a, C_a = _diagonalize_with_occupations(
            F_a, basis, system.n_alpha, occupations_alpha
        )
        eps_b, C_b = _diagonalize_with_occupations(
            F_b, basis, system.n_beta, occupations_beta
        )
        D_a_candidate = _density_from_occupied(C_a, system.n_alpha)
        D_b_candidate = _density_from_occupied(C_b, system.n_beta)

        D_a_new = (1.0 - damping) * D_a_candidate + damping * D_a
        D_b_new = (1.0 - damping) * D_b_candidate + damping * D_b
        density_err = max(_density_error(D_a_new, D_a), _density_error(D_b_new, D_b))

        F_a_new, F_b_new, *_ = build_fock_matrices(
            h_alpha, h_beta, g, D_a_new, D_b_new
        )
        energy = calculate_electronic_energy(
            h_alpha, h_beta, F_a_new, F_b_new, D_a_new, D_b_new
        )
        R_a_new = _commutator(F_a_new, D_a_new)
        R_b_new = _commutator(F_b_new, D_b_new)
        comm_norm = float(np.sqrt(np.linalg.norm(R_a_new)**2 + np.linalg.norm(R_b_new)**2))
        energy_history.append(energy)

        energy_err = np.inf if previous_energy is None else abs(energy - previous_energy)
        if verbose:
            print(
                f"UHF-SCF {iteration:4d}: E={energy:.12f} Ha, "
                f"dE={energy_err:.3e}, dD={density_err:.3e}, "
                f"|[F,D]|={comm_norm:.3e}"
            )

        D_a, D_b = D_a_new, D_b_new
        previous_energy = energy
        F_a, F_b = F_a_new, F_b_new

        if (energy_err < energy_tolerance and density_err < density_tolerance
                and comm_norm < commutator_tolerance):
            converged = True
            break

    # Re-diagonalize the final, self-consistent Fock operators. This ensures
    # returned orbitals and densities agree when the iteration has converged.
    eps_a, C_a = _diagonalize_with_occupations(F_a, basis, system.n_alpha, occupations_alpha)
    eps_b, C_b = _diagonalize_with_occupations(F_b, basis, system.n_beta, occupations_beta)
    D_a = _density_from_occupied(C_a, system.n_alpha)
    D_b = _density_from_occupied(C_b, system.n_beta)
    F_a, F_b, *_ = build_fock_matrices(h_alpha, h_beta, g, D_a, D_b)
    energy = calculate_electronic_energy(h_alpha, h_beta, F_a, F_b, D_a, D_b)

    fem_a, norms_a = _fem_coefficients(C_a, basis, orbital_sets)
    fem_b, norms_b = _fem_coefficients(C_b, basis, orbital_sets)
    return FEMUHFSCFResult(
        energy=float(energy), converged=converged, iterations=iteration,
        density_error=float(density_err), commutator_norm=float(comm_norm),
        energy_history=np.asarray(energy_history),
        coefficients_alpha=C_a, coefficients_beta=C_b,
        orbital_energies_alpha=eps_a, orbital_energies_beta=eps_b,
        density_alpha=D_a, density_beta=D_b,
        fock_alpha=F_a, fock_beta=F_b,
        orbital_basis=basis, orbital_sets=orbital_sets,
        coulomb_tensor=g,
        fem_coefficients_alpha=fem_a, fem_coefficients_beta=fem_b,
        orbital_norms_alpha=norms_a, orbital_norms_beta=norms_b,
    )
