"""Full-space, matrix-free Roothaan UHF-SCF in the Q1 FEM basis.

Unlike ``scf.fem_scf`` this module does not truncate the one-electron FEM
space to a small list of molecular orbitals.  Fock operators act directly on
all free FEM coefficients.  The nonlocal exchange action is evaluated with
transition-density Poisson solves, so no four-index tensor or dense Fock
matrix is formed.

The implementation follows the project convention
    Psi_m(rho,phi,z) = exp(-i*m*phi) psi_m(rho,z) / sqrt(2*pi).
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict
import warnings

import numpy as np
from scipy.sparse.linalg import LinearOperator, lobpcg, splu

from operators.fem import assemble_fem_matrices
from scf.fem_uhf import (
    _validate_mesh,
    _restore_grid,
    _orthonormalize,
    _solve_one_electron,
    _filter_z_parity,
    _normalise_occupation_map,
    _solve_transition_potential,
    _solve_hartree,
    _assemble_product_load,
    _integrate_density_potential,
    _build_pair_potentials,
    _build_orbital_records,
)
from integrals.poisson import integrate_orbital_pair_potential


@dataclass
class FEMFullUHFResult:
    energy: float
    converged: bool
    iterations: int
    energy_history: np.ndarray
    density_error: float
    residual_norm: float
    coefficients_alpha: Dict[int, np.ndarray]
    coefficients_beta: Dict[int, np.ndarray]
    orbital_energies_alpha: Dict[int, np.ndarray]
    orbital_energies_beta: Dict[int, np.ndarray]
    orbitals_alpha: Dict[int, np.ndarray]
    orbitals_beta: Dict[int, np.ndarray]
    density_alpha: np.ndarray
    density_beta: np.ndarray
    occupations_alpha: Dict[int, int]
    occupations_beta: Dict[int, int]
    fem_dimensions: Dict[int, int]
    orbital_norms_alpha: Dict[int, np.ndarray]
    orbital_norms_beta: Dict[int, np.ndarray]


def _parse_parity(parity_by_m, m_values, z_nodes):
    parity = {}
    if parity_by_m is None:
        return parity
    unknown = set(map(int, parity_by_m)) - set(m_values)
    if unknown:
        raise ValueError(f"parity_by_m contains unavailable m sectors: {sorted(unknown)}")
    if not np.allclose(z_nodes, -z_nodes[::-1], rtol=1e-10, atol=1e-10):
        raise ValueError("z-parity restrictions require a z-symmetric mesh")
    for m in m_values:
        value = parity_by_m.get(m)
        if value is None:
            continue
        if isinstance(value, str):
            value = {"even": 1, "odd": -1}.get(value.lower())
        if value not in (1, -1):
            raise ValueError("parity values must be 'even', 'odd', +1 or -1")
        parity[m] = int(value)
    return parity


def _reflection_permutation(free, n_rho, n_z):
    """Map each free coefficient to the coefficient reflected in z."""
    lookup = {int(g): i for i, g in enumerate(free)}
    reflected_global = (free // n_z) * n_z + (n_z - 1 - free % n_z)
    try:
        return np.asarray([lookup[int(g)] for g in reflected_global], dtype=int)
    except KeyError as exc:
        raise ValueError("FEM free-index set is not invariant under z reflection") from exc


def _make_projector(free, nr, nz, parity):
    if parity is None:
        return lambda x: x
    perm = _reflection_permutation(free, nr, nz)
    def project(x):
        return 0.5 * (x + parity * x[perm])
    return project


def _s_orthonormalize(C, S):
    return _orthonormalize(C, S)


def _initial_occupied_orbitals(H, S, free, nr, nz, m, nocc, parity,
                               Z, B, tol):
    if nocc == 0:
        return np.empty((H.shape[0], 0), dtype=np.complex128), np.empty(0)
    roots = min(H.shape[0] - 1, max(2 * nocc + 8, 24)) if parity is not None else nocc
    sigma = -0.6 * Z * Z - 0.5 * B * m
    eps, C = _solve_one_electron(
        H, S, roots, sigma, tol, max(2000, 20 * H.shape[0]), None
    )
    if parity is not None:
        eps, C = _filter_z_parity(eps, C, free, nr, nz, parity)
        if len(eps) < nocc:
            raise RuntimeError(
                f"Only {len(eps)} states of requested parity found in m={m}; need {nocc}"
            )
    C = _s_orthonormalize(C[:, :nocc], S)
    return C, eps[:nocc]


def _build_energy(Ca, Cb, sectors, rho, z, quadrature_order):
    records, orbitals, densities = _build_orbital_records(Ca, Cb, sectors, rho, z)
    all_records = records["alpha"] + records["beta"]
    vh = _solve_hartree(all_records, rho, z, quadrature_order)
    e_one = 0.0
    for spin, coeffs in (("alpha", Ca), ("beta", Cb)):
        for m, C in coeffs.items():
            e_one += float(np.trace(C.conj().T @ (getattr(sectors[m], f"H_{spin}") @ C)).real)
    e_h = 0.5 * _integrate_density_potential(
        all_records, vh, rho, z, quadrature_order
    )
    pair_pots = _build_pair_potentials(records, rho, z, quadrature_order)
    e_x = 0.0
    for spin in ("alpha", "beta"):
        items = records[spin]
        pots = pair_pots[spin]
        for i in range(len(items)):
            for j in range(i, len(items)):
                oi, oj = items[i], items[j]
                value = integrate_orbital_pair_potential(
                    orbital_p=oj.psi, orbital_r=oi.psi,
                    potential=pots[(i, j)], rho_nodes=rho, z_nodes=z,
                    quadrature_order=quadrature_order,
                )
                e_x -= float(np.real(value)) * (1.0 if i == j else 2.0) * 0.5
    return e_one + e_h + e_x, records, orbitals, densities, vh


def _make_fock_operator(m, spin, H, S, free, rho, z, quadrature_order,
                        vh, occupied_records, parity_projector):
    nr, nz = len(rho), len(z)
    n = H.shape[0]

    def matvec(vector):
        x = parity_projector(np.asarray(vector, dtype=np.complex128).reshape(-1))
        psi_x = _restore_grid(x, free, nr, nz)
        result = np.asarray(H @ x, dtype=np.complex128)
        hartree_load = _assemble_product_load(
            psi_x, vh, rho, z, quadrature_order
        )
        result += hartree_load[free]
        for rec in occupied_records:
            # K_i x = psi_i(r) * [G_{|m_i-m|}(psi_i^* x)](r).
            potential = _solve_transition_potential(
                rec.psi, psi_x, rec.m, m, rho, z, quadrature_order
            )
            exchange_load = _assemble_product_load(
                rec.psi, potential, rho, z, quadrature_order
            )
            result -= exchange_load[free]
        return parity_projector(result)

    def matmat(matrix):
        matrix = np.asarray(matrix)
        return np.column_stack([matvec(matrix[:, j]) for j in range(matrix.shape[1])])

    return LinearOperator((n, n), matvec=matvec, matmat=matmat,
                          dtype=np.complex128)


def _make_preconditioner(T, S, shift):
    lu = splu((T + shift * S).tocsc())
    n = T.shape[0]
    def solve(x):
        x = np.asarray(x)
        def one(v):
            if np.iscomplexobj(v):
                return lu.solve(v.real) + 1j * lu.solve(v.imag)
            return lu.solve(v)
        if x.ndim == 1:
            return one(x)
        return np.column_stack([one(x[:, j]) for j in range(x.shape[1])])
    return LinearOperator((n, n), matvec=solve, matmat=solve, dtype=np.complex128)


def _subspace_distance(Cnew, Cold, S):
    if Cnew.shape[1] == 0:
        return 0.0
    overlap = Cnew.conj().T @ (S @ Cold)
    value = 2.0 * Cnew.shape[1] - 2.0 * float(np.linalg.norm(overlap, ord="fro") ** 2)
    return float(np.sqrt(max(value, 0.0)) / np.sqrt(Cnew.shape[1]))


def _align_subspace(Cnew, Cold, S):
    if Cnew.shape[1] == 0:
        return Cnew
    overlap = Cnew.conj().T @ (S @ Cold)
    U, _, Vh = np.linalg.svd(overlap, full_matrices=False)
    return Cnew @ (U @ Vh)


def _solve_fock_block(F, S, M, X0, projector, tol, maxiter):
    if X0.shape[1] == 0:
        return X0.copy(), np.empty(0), 0.0
    X0 = projector(X0)
    # LOBPCG is a generalized Hermitian eigensolver and works directly with
    # the sparse FEM overlap matrix.  No inverse square root of S is formed.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        values, vectors, _, residual_history = lobpcg(
            F, X0, B=S, M=M, largest=False, tol=tol,
            maxiter=maxiter, retLambdaHistory=True,
            retResidualNormsHistory=True,
        )
    order = np.argsort(values)
    values = np.asarray(values[order], dtype=float)
    vectors = np.asarray(vectors[:, order], dtype=np.complex128)
    vectors = projector(vectors)
    vectors = _s_orthonormalize(vectors, S)
    residuals = []
    for j, value in enumerate(values):
        r = F @ vectors[:, j] - value * (S @ vectors[:, j])
        residuals.append(np.linalg.norm(r))
    return vectors, values, float(max(residuals, default=0.0))


def run_uhf_fem_full(
    system, rho_nodes, z_nodes, m_values,
    occupations_alpha=None, occupations_beta=None,
    parity_by_m=None, quadrature_order=8, max_iterations=100,
    energy_tolerance=1e-9, density_tolerance=1e-7,
    residual_tolerance=1e-6, eigensolver_tolerance=1e-7,
    eigensolver_maxiter=80, damping=0.15, verbose=False,
):
    """Run UHF-SCF directly in the complete free-DOF FEM basis.

    The occupied subspace is updated by generalized LOBPCG diagonalization
    of matrix-free Fock operators.  ``damping`` mixes old and new occupied
    subspaces (0 means no damping).  Occupations are fixed per m sector.
    """
    rho, z = _validate_mesh(rho_nodes, z_nodes)
    m_values = [int(m) for m in np.asarray(m_values)]
    if not m_values or len(set(m_values)) != len(m_values):
        raise ValueError("m_values must be non-empty and unique")
    if not 0.0 <= damping < 1.0:
        raise ValueError("damping must satisfy 0 <= damping < 1")
    if quadrature_order < 1:
        raise ValueError("quadrature_order must be positive")

    n_alpha, n_beta = int(system.n_alpha), int(system.n_beta)
    occ_a = _normalise_occupation_map(occupations_alpha, m_values, n_alpha, "occupations_alpha")
    occ_b = _normalise_occupation_map(occupations_beta, m_values, n_beta, "occupations_beta")
    if occ_a is None or occ_b is None:
        raise ValueError("For full FEM SCF, specify occupations_alpha and occupations_beta explicitly")
    parity = _parse_parity(parity_by_m, m_values, z)

    sectors = {}
    Ca, Cb = {}, {}
    eps_a, eps_b = {}, {}
    preconditioners = {}
    projectors = {}
    for m in m_values:
        T, S, V, free = assemble_fem_matrices(
            rho, z, system.Z, system.B, m, spin=0.0,
            quadrature_order=quadrature_order,
        )
        H0 = (T + V).tocsc()
        Ha = (H0 + 0.5 * system.B * S).tocsc()
        Hb = (H0 - 0.5 * system.B * S).tocsc()
        sectors[m] = SimpleNamespace(
            T=T, S=S, H_alpha=Ha, H_beta=Hb,
            free_indices=free, dimension=H0.shape[0],
        )
        projectors[m] = _make_projector(free, len(rho), len(z), parity.get(m))
        shift = max(0.5 * float(system.Z) ** 2, 1.0)
        preconditioners[m] = _make_preconditioner(T, S, shift)
        Ca[m], eps_a[m] = _initial_occupied_orbitals(
            Ha, S, free, len(rho), len(z), m, occ_a[m], parity.get(m),
            system.Z, system.B, eigensolver_tolerance,
        )
        Cb[m], eps_b[m] = _initial_occupied_orbitals(
            Hb, S, free, len(rho), len(z), m, occ_b[m], parity.get(m),
            system.Z, system.B, eigensolver_tolerance,
        )

    energy_history = []
    converged = False
    density_error = np.inf
    residual_norm = np.inf
    energies_current = None

    for iteration in range(1, max_iterations + 1):
        energy, records, orbitals, densities, vh = _build_energy(
            Ca, Cb, sectors, rho, z, quadrature_order
        )
        energy_history.append(energy)
        new_C = {"alpha": {}, "beta": {}}
        new_eps = {"alpha": {}, "beta": {}}
        max_residual = 0.0

        for spin, coeffs, occupations in (("alpha", Ca, occ_a), ("beta", Cb, occ_b)):
            spin_records = records[spin]
            for m in m_values:
                nocc = occupations[m]
                if nocc == 0:
                    new_C[spin][m] = coeffs[m].copy()
                    new_eps[spin][m] = np.empty(0)
                    continue
                H = getattr(sectors[m], f"H_{spin}")
                F = _make_fock_operator(
                    m, spin, H, sectors[m].S, sectors[m].free_indices,
                    rho, z, quadrature_order, vh, spin_records,
                    projectors[m],
                )
                X, values, _ = _solve_fock_block(
                    F, sectors[m].S, preconditioners[m], coeffs[m],
                    projectors[m], eigensolver_tolerance,
                    eigensolver_maxiter,
                )
                X = _align_subspace(X, coeffs[m], sectors[m].S)
                if damping:
                    X = _s_orthonormalize(
                        (1.0 - damping) * X + damping * coeffs[m],
                        sectors[m].S,
                    )
                # Residual of the actual accepted occupied subspace.  This
                # is invariant to rotations among occupied orbitals.
                FX = F @ X
                F_occ = X.conj().T @ FX
                R_occ = FX - (sectors[m].S @ X) @ F_occ
                res = float(np.linalg.norm(R_occ) / np.sqrt(max(X.shape[1], 1)))
                max_residual = max(max_residual, res)
                new_C[spin][m] = X
                new_eps[spin][m] = values

        density_error = 0.0
        for m in m_values:
            S = sectors[m].S
            density_error = max(
                density_error,
                _subspace_distance(new_C["alpha"][m], Ca[m], S),
                _subspace_distance(new_C["beta"][m], Cb[m], S),
            )
        Ca, Cb = new_C["alpha"], new_C["beta"]
        eps_a, eps_b = new_eps["alpha"], new_eps["beta"]
        residual_norm = max_residual

        # Evaluate the updated density so that the printed energy belongs to
        # the orbitals just accepted, not the previous SCF iterate.
        new_energy, _, _, _, _ = _build_energy(
            Ca, Cb, sectors, rho, z, quadrature_order
        )
        dE = abs(new_energy - energy)
        energy_history[-1] = new_energy
        if verbose:
            print(
                f"FEM-FULL-UHF {iteration:3d}: E={new_energy:.12f} Ha, "
                f"dE={dE:.3e}, dP={density_error:.3e}, "
                f"res={residual_norm:.3e}"
            )
        if (dE < energy_tolerance and density_error < density_tolerance
                and residual_norm < residual_tolerance):
            converged = True
            break

    # Final orbital grids, densities and metric norms.
    final_energy, records, orbitals, densities, _ = _build_energy(
        Ca, Cb, sectors, rho, z, quadrature_order
    )
    norms_a, norms_b = {}, {}
    for m in m_values:
        S = sectors[m].S
        norms_a[m] = np.real(np.diag(Ca[m].conj().T @ (S @ Ca[m])))
        norms_b[m] = np.real(np.diag(Cb[m].conj().T @ (S @ Cb[m])))

    return FEMFullUHFResult(
        energy=float(final_energy), converged=converged,
        iterations=iteration, energy_history=np.asarray(energy_history),
        density_error=float(density_error), residual_norm=float(residual_norm),
        coefficients_alpha=Ca, coefficients_beta=Cb,
        orbital_energies_alpha=eps_a, orbital_energies_beta=eps_b,
        orbitals_alpha=orbitals["alpha"], orbitals_beta=orbitals["beta"],
        density_alpha=densities["alpha"], density_beta=densities["beta"],
        occupations_alpha=occ_a, occupations_beta=occ_b,
        fem_dimensions={m: sectors[m].dimension for m in m_values},
        orbital_norms_alpha=norms_a, orbital_norms_beta=norms_b,
    )
