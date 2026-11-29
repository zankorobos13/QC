"""Occupied-orbital UHF directly in the FEM representation.

This implementation deliberately does not build the four-index MO tensor
``g[p,q,r,s]`` and does not construct a full FEM exchange matrix.
Instead it optimizes only the occupied FEM orbitals.  Coulomb and exchange
potentials are obtained from the existing cylindrical FEM Poisson solver.

The orbital convention is the project convention
    Psi_m(rho,phi,z) = exp(-i*m*phi) psi_m(rho,z) / sqrt(2*pi).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh, splu

from integrals.poisson import (
    _get_poisson_factorization,
    _mesh_quadrature_data,
    _solve_factorized,
    _transition_charge,
    assemble_poisson_rhs_from_orbitals,
    integrate_orbital_pair_potential,
)
from operators.fem import assemble_fem_matrices


@dataclass
class FEMUHFResult:
    """Result of FEM-UHF with occupied and canonical virtual orbitals.

    Coefficients and projected Fock matrices are dictionaries keyed by m.
    The nonlinear SCF step optimizes occupied orbitals; virtual orbitals are
    constructed afterward in the selected one-electron trial subspace.
    """

    energy: float
    converged: bool
    iterations: int
    gradient_norm: float
    energy_history: np.ndarray

    coefficients_alpha: Dict[int, np.ndarray]
    coefficients_beta: Dict[int, np.ndarray]
    orbital_energies_alpha: Dict[int, np.ndarray]
    orbital_energies_beta: Dict[int, np.ndarray]
    fock_occupied_alpha: Dict[int, np.ndarray]
    fock_occupied_beta: Dict[int, np.ndarray]
    fock_alpha: Dict[int, np.ndarray]
    fock_beta: Dict[int, np.ndarray]

    orbitals_alpha: Dict[int, np.ndarray]
    orbitals_beta: Dict[int, np.ndarray]
    density_alpha: np.ndarray
    density_beta: np.ndarray
    occupations_alpha: Dict[int, int]
    occupations_beta: Dict[int, int]
    orbital_counts_alpha: Dict[int, int]
    orbital_counts_beta: Dict[int, int]


@dataclass
class _Sector:
    m: int
    T: object
    S: object
    H0: object
    H_alpha: object
    H_beta: object
    free_indices: np.ndarray
    s_lu: object
    preconditioner_lu: object
    initial_energies: np.ndarray
    initial_coefficients: np.ndarray


@dataclass
class _Orbital:
    spin: str
    m: int
    local_index: int
    coefficients: np.ndarray
    psi: np.ndarray


@dataclass
class _Evaluation:
    energy: float
    fock_action_alpha: Dict[int, np.ndarray]
    fock_action_beta: Dict[int, np.ndarray]
    projected_fock_alpha: Dict[int, np.ndarray]
    projected_fock_beta: Dict[int, np.ndarray]
    covector_alpha: Dict[int, np.ndarray]
    covector_beta: Dict[int, np.ndarray]
    preconditioned_alpha: Dict[int, np.ndarray]
    preconditioned_beta: Dict[int, np.ndarray]
    gradient_norm: float
    density_alpha: np.ndarray
    density_beta: np.ndarray
    orbitals_alpha: Dict[int, np.ndarray]
    orbitals_beta: Dict[int, np.ndarray]
    hartree_potential: np.ndarray
    pair_potentials_alpha: Dict[tuple, np.ndarray]
    pair_potentials_beta: Dict[tuple, np.ndarray]


def _validate_mesh(rho_nodes, z_nodes):
    rho = np.asarray(rho_nodes, dtype=float)
    z = np.asarray(z_nodes, dtype=float)
    if rho.ndim != 1 or z.ndim != 1:
        raise ValueError("rho_nodes and z_nodes must be one-dimensional")
    if len(rho) < 3 or len(z) < 3:
        raise ValueError("Each mesh must contain at least three nodes")
    if np.any(np.diff(rho) <= 0) or np.any(np.diff(z) <= 0):
        raise ValueError("Mesh nodes must be strictly increasing")
    if rho[0] < 0:
        raise ValueError("rho_nodes cannot be negative")
    if not np.isclose(rho[0], 0.0):
        raise ValueError("The radial mesh must start at rho=0")
    return rho, z


def _orthonormalize(C, S):
    """Symmetric S-orthonormalization (polar retraction)."""
    if C.shape[1] == 0:
        return C.copy()
    gram = C.conj().T @ (S @ C)
    gram = 0.5 * (gram + gram.conj().T)
    values, vectors = np.linalg.eigh(gram)
    if np.min(values) <= 1e-12:
        raise np.linalg.LinAlgError("Occupied orbitals became linearly dependent")
    invsqrt = (vectors / np.sqrt(values)) @ vectors.conj().T
    return C @ invsqrt


def _solve_one_electron(h, S, n_roots, sigma, tol, maxiter, ncv):
    n = h.shape[0]
    if n_roots == 0:
        return np.empty(0), np.empty((n, 0), dtype=np.complex128)
    if n_roots >= n - 1:
        e, C = eigh(h.toarray(), S.toarray(), subset_by_index=(0, n_roots - 1), driver="gvx")
    else:
        local_ncv = ncv if ncv is not None else min(n, max(2 * n_roots + 8, 24))
        e, C = eigsh(
            h, k=n_roots, M=S, sigma=sigma, which="LM", tol=tol,
            maxiter=maxiter, ncv=local_ncv,
        )
    order = np.argsort(e)
    return np.asarray(e[order]), np.asarray(C[:, order], dtype=np.complex128)


def _filter_z_parity(energies, coefficients, free_indices, n_rho, n_z,
                     parity, tolerance=1e-7):
    """Keep one-electron eigenvectors with a specified z-reflection parity.

    ``parity`` is +1 (even) or -1 (odd).  This is important for atoms at
    B=0: in an m=0 sector, 2s and 2p_z are nearly degenerate, and their
    numerical energy ordering can swap on a finite mesh.
    """
    parity = int(parity)
    kept_e = []
    kept_c = []
    for energy, vector in zip(energies, coefficients.T):
        psi = _restore_grid(vector, free_indices, n_rho, n_z)
        norm = np.linalg.norm(psi)
        if norm == 0.0:
            continue
        defect = np.linalg.norm(psi - parity * psi[:, ::-1]) / norm
        if defect < tolerance:
            kept_e.append(float(energy))
            kept_c.append(vector)
    if kept_c:
        return np.asarray(kept_e), np.column_stack(kept_c)
    return np.empty(0), np.empty((coefficients.shape[0], 0), dtype=np.complex128)


def _normalise_occupation_map(occupations, m_values, n_electrons, name):
    if occupations is None:
        return None
    result = {int(m): int(occupations.get(int(m), 0)) for m in m_values}
    unknown = set(int(k) for k in occupations) - set(int(m) for m in m_values)
    if unknown:
        raise ValueError(f"{name} contains unavailable m sectors: {sorted(unknown)}")
    if any(v < 0 for v in result.values()):
        raise ValueError(f"{name} cannot contain negative occupations")
    if sum(result.values()) != n_electrons:
        raise ValueError(f"The occupations in {name} must sum to {n_electrons}")
    return result


def _choose_orbital_space(energies_by_m, n_electrons, n_orbitals,
                          spin_shift, explicit_occupations, spin_name):
    """Choose occupied states and a larger orbital space by Aufbau.

    With explicit occupations, the requested occupied states are reserved
    first; remaining slots are filled with the lowest-energy unoccupied
    one-electron states across all supplied m sectors.
    """
    if n_orbitals < n_electrons:
        raise ValueError(
            f"n_orbitals_{spin_name} ({n_orbitals}) must be >= "
            f"the number of {spin_name} electrons ({n_electrons})"
        )

    candidates = []
    for m, energies in energies_by_m.items():
        for i, energy in enumerate(energies):
            candidates.append((float(energy + spin_shift), int(m), int(i)))
    candidates.sort(key=lambda item: item[0])

    if explicit_occupations is None:
        if n_orbitals > len(candidates):
            raise ValueError(
                f"Requested {n_orbitals} {spin_name} orbitals, but only "
                f"{len(candidates)} one-electron states are available"
            )
        selected = candidates[:n_orbitals]
        occupied = candidates[:n_electrons]
        occ_counts = {int(m): 0 for m in energies_by_m}
        for _, m, _ in occupied:
            occ_counts[m] += 1
    else:
        occ_counts = dict(explicit_occupations)
        reserved = []
        for m, nocc in occ_counts.items():
            if nocc > len(energies_by_m[m]):
                raise ValueError(f"Not enough states in m={m} for {spin_name} occupation")
            for i in range(nocc):
                reserved.append((float(energies_by_m[m][i] + spin_shift), int(m), int(i)))
        reserved_keys = {(m, i) for _, m, i in reserved}
        remaining = [item for item in candidates if (item[1], item[2]) not in reserved_keys]
        n_extra = n_orbitals - n_electrons
        if n_extra > len(remaining):
            raise ValueError(
                f"Requested {n_orbitals} {spin_name} orbitals, but only "
                f"{n_electrons + len(remaining)} states are available"
            )
        selected = reserved + remaining[:n_extra]

    orbital_counts = {int(m): 0 for m in energies_by_m}
    for _, m, _ in selected:
        orbital_counts[m] += 1
    return occ_counts, orbital_counts


def _restore_grid(coefficients, free_indices, n_rho, n_z):
    full = np.zeros(n_rho * n_z, dtype=np.complex128)
    full[free_indices] = coefficients
    return full.reshape(n_rho, n_z)


def _build_orbital_records(C_alpha, C_beta, sectors, rho_nodes, z_nodes):
    records = {"alpha": [], "beta": []}
    orbitals = {"alpha": {}, "beta": {}}
    densities = {
        "alpha": np.zeros((len(rho_nodes), len(z_nodes)), dtype=float),
        "beta": np.zeros((len(rho_nodes), len(z_nodes)), dtype=float),
    }
    for spin, coeffs in (("alpha", C_alpha), ("beta", C_beta)):
        for m, C in coeffs.items():
            sector = sectors[m]
            psi_sector = []
            for j in range(C.shape[1]):
                psi = _restore_grid(C[:, j], sector.free_indices, len(rho_nodes), len(z_nodes))
                psi_sector.append(psi)
                records[spin].append(_Orbital(spin, m, j, C[:, j].copy(), psi))
                densities[spin] += np.abs(psi) ** 2
            orbitals[spin][m] = (
                np.asarray(psi_sector, dtype=np.complex128)
                if psi_sector else np.empty((0, len(rho_nodes), len(z_nodes)), dtype=np.complex128)
            )
    return records, orbitals, densities


def _boundary_radius(rho_nodes, z_nodes):
    """Effective radius for the symmetric monopole boundary correction.

    A constant boundary value Q/Rb gives a symmetric rank-one correction
    to the Dirichlet Green operator.  Unlike the pointwise Q/r boundary
    used by the legacy tensor path, this preserves variational consistency.
    """
    return float(min(rho_nodes[-1], abs(z_nodes[0]), abs(z_nodes[-1])))


def _solve_transition_potential(orbital_q, orbital_s, m_q, m_s,
                                rho_nodes, z_nodes, quadrature_order):
    """Solve one transition Poisson problem with a symmetric boundary map."""
    k = abs(int(m_q) - int(m_s))
    lu, _, free, _ = _get_poisson_factorization(
        rho_nodes, z_nodes, k, quadrature_order
    )
    rhs = assemble_poisson_rhs_from_orbitals(
        orbital_q, orbital_s, rho_nodes, z_nodes, free, quadrature_order
    )
    coefficients = _solve_factorized(lu, rhs)
    potential = np.zeros((len(rho_nodes), len(z_nodes)), dtype=np.complex128)
    potential.ravel()[free] = coefficients

    if k == 0:
        charge = _transition_charge(
            orbital_q, orbital_s, rho_nodes, z_nodes, quadrature_order
        )
        potential += charge / _boundary_radius(rho_nodes, z_nodes)
    return potential


def _solve_hartree(orbital_records, rho_nodes, z_nodes, quadrature_order):
    """One k=0 Poisson solve for the sum of all occupied densities.

    The source is assembled from the interpolated orbitals at quadrature
    points, rather than interpolating a nodal |psi|^2 approximation.  A
    homogeneous Dirichlet Green operator plus a constant Q/Rb monopole
    correction is used so that the discrete Coulomb map is symmetric and
    the analytic orbital gradient is the derivative of the energy.
    """
    lu, _, free, _ = _get_poisson_factorization(
        rho_nodes, z_nodes, 0, quadrature_order
    )
    mesh = _mesh_quadrature_data(rho_nodes, z_nodes, quadrature_order)
    nodes = mesh["nodes"]
    n_total = len(rho_nodes) * len(z_nodes)
    Nq = mesh["shape_values"]
    Wq = mesh["quadrature_weights"]
    density_q = np.zeros((len(Nq), len(nodes)), dtype=float)
    for rec in orbital_records:
        local = rec.psi.ravel()[nodes]
        value = np.einsum("ei,qi->qe", local, Nq, optimize=True)
        density_q += np.abs(value) ** 2
    charge = float(np.sum(Wq * density_q))
    local_rhs = 2.0 * np.einsum(
        "qe,qe,qi->ei", Wq, density_q, Nq, optimize=True
    )

    rhs_full = np.zeros(n_total, dtype=np.complex128)
    np.add.at(rhs_full, nodes.ravel(), local_rhs.ravel())
    coeff = _solve_factorized(lu, rhs_full[free])

    # Homogeneous Dirichlet Green operator is symmetric.  Add the
    # constant monopole correction Q/Rb; its contribution to the
    # pair energy is Q^2/(2 Rb), hence remains variationally consistent.
    potential = np.zeros((len(rho_nodes), len(z_nodes)), dtype=np.complex128)
    potential.ravel()[free] = coeff
    potential += charge / _boundary_radius(rho_nodes, z_nodes)
    return potential


def _assemble_product_load(orbital, potential, rho_nodes, z_nodes, quadrature_order):
    """Assemble b_mu = integral rho N_mu * orbital * potential d(rho) dz."""
    mesh = _mesh_quadrature_data(rho_nodes, z_nodes, quadrature_order)
    nodes = mesh["nodes"]
    a_local = orbital.ravel()[nodes]
    v_local = potential.ravel()[nodes]
    Nq = mesh["shape_values"]
    Wq = mesh["quadrature_weights"]
    a_value = np.einsum("ei,qi->qe", a_local, Nq, optimize=True)
    v_value = np.einsum("ei,qi->qe", v_local, Nq, optimize=True)
    local_load = np.einsum(
        "qe,qe,qi->ei", Wq, a_value * v_value, Nq, optimize=True
    )
    full = np.zeros(len(rho_nodes) * len(z_nodes), dtype=np.complex128)
    np.add.at(full, nodes.ravel(), local_load.ravel())
    return full


def _integrate_density_potential(orbital_records, potential, rho_nodes, z_nodes, quadrature_order):
    mesh = _mesh_quadrature_data(rho_nodes, z_nodes, quadrature_order)
    nodes = mesh["nodes"]
    Nq = mesh["shape_values"]
    Wq = mesh["quadrature_weights"]
    density_q = np.zeros((len(Nq), len(nodes)), dtype=float)
    for rec in orbital_records:
        local = rec.psi.ravel()[nodes]
        psi_q = np.einsum("ei,qi->qe", local, Nq, optimize=True)
        density_q += np.abs(psi_q) ** 2
    v_local = potential.ravel()[nodes]
    v_q = np.einsum("ei,qi->qe", v_local, Nq, optimize=True)
    return float(np.sum(Wq * density_q * v_q).real)


def _build_pair_potentials(records, rho_nodes, z_nodes, quadrature_order):
    """Build each unordered same-spin transition potential once."""
    potentials = {"alpha": {}, "beta": {}}
    for spin in ("alpha", "beta"):
        items = records[spin]
        for i in range(len(items)):
            oi = items[i]
            for j in range(i, len(items)):
                oj = items[j]
                k = abs(oi.m - oj.m)
                potentials[spin][(i, j)] = _solve_transition_potential(
                    orbital_q=oi.psi,
                    orbital_s=oj.psi,
                    m_q=oi.m,
                    m_s=oj.m,
                    rho_nodes=rho_nodes,
                    z_nodes=z_nodes,
                    quadrature_order=quadrature_order,
                )
    return potentials


def _pair_potential(potentials, i, j):
    if i <= j:
        return potentials[(i, j)]
    return np.conjugate(potentials[(j, i)])


def _evaluate_state(C_alpha, C_beta, sectors, rho_nodes, z_nodes, quadrature_order):
    records, orbitals, densities = _build_orbital_records(
        C_alpha, C_beta, sectors, rho_nodes, z_nodes
    )
    all_records = records["alpha"] + records["beta"]
    hartree = _solve_hartree(all_records, rho_nodes, z_nodes, quadrature_order)
    pair_potentials = _build_pair_potentials(records, rho_nodes, z_nodes, quadrature_order)

    # One-electron energy.
    e_one = 0.0
    for spin, coeffs in (("alpha", C_alpha), ("beta", C_beta)):
        for m, C in coeffs.items():
            H = sectors[m].H_alpha if spin == "alpha" else sectors[m].H_beta
            e_one += float(np.trace(C.conj().T @ (H @ C)).real)

    # Coulomb energy: 1/2 integral rho_total * V_H.
    e_hartree = 0.5 * _integrate_density_potential(
        all_records, hartree, rho_nodes, z_nodes, quadrature_order
    )

    # Exchange energy: -1/2 sum_{ij} (ij|ji), using unordered pairs.
    e_exchange = 0.0
    for spin in ("alpha", "beta"):
        items = records[spin]
        pots = pair_potentials[spin]
        for i in range(len(items)):
            for j in range(i, len(items)):
                oi, oj = items[i], items[j]
                vij = integrate_orbital_pair_potential(
                    orbital_p=oj.psi,
                    orbital_r=oi.psi,
                    potential=pots[(i, j)],
                    rho_nodes=rho_nodes,
                    z_nodes=z_nodes,
                    quadrature_order=quadrature_order,
                )
                multiplicity = 1.0 if i == j else 2.0
                e_exchange -= 0.5 * multiplicity * float(np.real(vij))

    energy = e_one + e_hartree + e_exchange

    # Apply the FEM Fock operator only to occupied orbitals.
    fock_action = {"alpha": {}, "beta": {}}
    projected = {"alpha": {}, "beta": {}}
    covectors = {"alpha": {}, "beta": {}}
    preconditioned = {"alpha": {}, "beta": {}}
    grad_norm_sq = 0.0

    for spin, coeffs in (("alpha", C_alpha), ("beta", C_beta)):
        spin_records = records[spin]
        index_by_sector = {m: [] for m in coeffs}
        for idx, rec in enumerate(spin_records):
            index_by_sector[rec.m].append(idx)

        for m, C in coeffs.items():
            sector = sectors[m]
            H = sector.H_alpha if spin == "alpha" else sector.H_beta
            nocc = C.shape[1]
            if nocc == 0:
                fock_action[spin][m] = np.empty_like(C)
                projected[spin][m] = np.empty((0, 0), dtype=np.complex128)
                covectors[spin][m] = np.empty_like(C)
                preconditioned[spin][m] = np.empty_like(C)
                continue

            FC = H @ C
            for local_j, rec_j_index in enumerate(index_by_sector[m]):
                rec_j = spin_records[rec_j_index]
                hartree_load = _assemble_product_load(
                    rec_j.psi, hartree, rho_nodes, z_nodes, quadrature_order
                )
                FC[:, local_j] += hartree_load[sector.free_indices]

                for i, rec_i in enumerate(spin_records):
                    potential_ij = _pair_potential(pair_potentials[spin], i, rec_j_index)
                    exchange_load = _assemble_product_load(
                        rec_i.psi, potential_ij, rho_nodes, z_nodes, quadrature_order
                    )
                    FC[:, local_j] -= exchange_load[sector.free_indices]

            Focc = C.conj().T @ FC
            Focc = 0.5 * (Focc + Focc.conj().T)
            # R is the S-metric Riemannian gradient:
            # R = S^{-1} F C - C (C^dagger F C).
            FC_array = np.asarray(FC, dtype=np.complex128)
            X = (
                sector.s_lu.solve(FC_array.real)
                + 1j * sector.s_lu.solve(FC_array.imag)
            )
            R = np.asarray(X - C @ Focc, dtype=np.complex128)

            # Elliptic (shifted kinetic) preconditioner.  A diagonal
            # approximation to T is too weak on this strongly nonuniform
            # atomic mesh and leads to very slow orbital rotations.  The
            # sparse factorization of T + mu*S is built once per sector.
            G = FC_array - sector.S @ C @ Focc
            D = sector.preconditioner_lu.solve(G.real) + 1j * sector.preconditioner_lu.solve(G.imag)
            D -= C @ (C.conj().T @ (sector.S @ D))

            fock_action[spin][m] = FC
            projected[spin][m] = Focc
            covectors[spin][m] = np.asarray(G, dtype=np.complex128)
            preconditioned[spin][m] = np.asarray(D, dtype=np.complex128)
            grad_norm_sq += float(np.trace(R.conj().T @ (sector.S @ R)).real)

    return _Evaluation(
        energy=float(energy),
        fock_action_alpha=fock_action["alpha"],
        fock_action_beta=fock_action["beta"],
        projected_fock_alpha=projected["alpha"],
        projected_fock_beta=projected["beta"],
        covector_alpha=covectors["alpha"],
        covector_beta=covectors["beta"],
        preconditioned_alpha=preconditioned["alpha"],
        preconditioned_beta=preconditioned["beta"],
        gradient_norm=float(np.sqrt(max(grad_norm_sq, 0.0))),
        density_alpha=densities["alpha"],
        density_beta=densities["beta"],
        orbitals_alpha=orbitals["alpha"],
        orbitals_beta=orbitals["beta"],
        hartree_potential=hartree,
        pair_potentials_alpha=pair_potentials["alpha"],
        pair_potentials_beta=pair_potentials["beta"],
    )


def _retract(C_dict, direction_dict, sectors, step):
    result = {}
    for m, C in C_dict.items():
        if C.shape[1] == 0:
            result[m] = C.copy()
        else:
            result[m] = _orthonormalize(
                C - step * direction_dict[m], sectors[m].S
            )
    return result


def _transport_tangent(vector_dict, new_coefficients, sectors):
    """Project a tangent vector at the old point onto the new tangent space."""
    transported = {}
    for m, vector in vector_dict.items():
        Cnew = new_coefficients[m]
        if Cnew.shape[1] == 0:
            transported[m] = vector.copy()
        else:
            transported[m] = vector - Cnew @ (Cnew.conj().T @ (sectors[m].S @ vector))
    return transported


def _dict_inner(left, right):
    value = 0.0
    for m in left:
        value += float(np.trace(left[m].conj().T @ right[m]).real)
    return value


def _make_pr_direction(current, previous_evaluation, previous_direction,
                        C_alpha, C_beta, sectors):
    """Preconditioned Riemannian Polak-Ribiere+ direction."""
    if previous_evaluation is None:
        return current.preconditioned_alpha, current.preconditioned_beta

    old_z_alpha = _transport_tangent(
        previous_evaluation.preconditioned_alpha, C_alpha, sectors
    )
    old_z_beta = _transport_tangent(
        previous_evaluation.preconditioned_beta, C_beta, sectors
    )
    old_d_alpha = _transport_tangent(previous_direction[0], C_alpha, sectors)
    old_d_beta = _transport_tangent(previous_direction[1], C_beta, sectors)

    numerator = _dict_inner(
        current.covector_alpha,
        {m: current.preconditioned_alpha[m] - old_z_alpha[m] for m in current.preconditioned_alpha},
    ) + _dict_inner(
        current.covector_beta,
        {m: current.preconditioned_beta[m] - old_z_beta[m] for m in current.preconditioned_beta},
    )
    denominator = (
        _dict_inner(previous_evaluation.covector_alpha, previous_evaluation.preconditioned_alpha)
        + _dict_inner(previous_evaluation.covector_beta, previous_evaluation.preconditioned_beta)
    )
    beta = max(0.0, numerator / denominator) if denominator > 1e-30 else 0.0

    direction_alpha = {
        m: current.preconditioned_alpha[m] + beta * old_d_alpha[m]
        for m in current.preconditioned_alpha
    }
    direction_beta = {
        m: current.preconditioned_beta[m] + beta * old_d_beta[m]
        for m in current.preconditioned_beta
    }

    slope = 2.0 * (
        _dict_inner(current.covector_alpha, direction_alpha)
        + _dict_inner(current.covector_beta, direction_beta)
    )
    if not np.isfinite(slope) or slope <= 0.0:
        direction_alpha = current.preconditioned_alpha
        direction_beta = current.preconditioned_beta
    return direction_alpha, direction_beta



def _canonicalize_orbital_space(C_occ, orbital_counts, spin, current, sectors,
                                rho_nodes, z_nodes, quadrature_order):
    """Append canonical virtual orbitals to the optimized occupied set.

    Occupied orbitals are canonicalized in their occupied block. Virtual
    trial functions are taken from the requested low-energy one-electron
    FEM subspace, projected against the occupied space, and canonicalized
    in the virtual-virtual Fock block.
    """
    occ_records = _build_orbital_records(
        C_occ if spin == "alpha" else {},
        C_occ if spin == "beta" else {},
        sectors, rho_nodes, z_nodes,
    )[0][spin]
    output_coefficients = {}
    output_orbitals = {}
    output_energies = {}
    output_fock = {}
    output_fock_occ = {}

    for m, n_total in orbital_counts.items():
        sector = sectors[m]
        C = C_occ[m]
        nocc = C.shape[1]
        nvirt = n_total - nocc
        H = sector.H_alpha if spin == "alpha" else sector.H_beta
        Focc = current.projected_fock_alpha[m] if spin == "alpha" else current.projected_fock_beta[m]

        if nocc:
            eps_occ, U_occ = np.linalg.eigh(0.5 * (Focc + Focc.conj().T))
            C_occ_can = C @ U_occ
            Focc_can = np.diag(eps_occ.astype(np.complex128))
        else:
            eps_occ = np.empty(0)
            C_occ_can = np.empty((H.shape[0], 0), dtype=np.complex128)
            Focc_can = np.empty((0, 0), dtype=np.complex128)

        if nvirt:
            V = sector.initial_coefficients[:, :n_total].copy()
            if nocc:
                V -= C @ (C.conj().T @ (sector.S @ V))
            gram = 0.5 * (V.conj().T @ (sector.S @ V) +
                          (V.conj().T @ (sector.S @ V)).conj().T)
            values, vectors = np.linalg.eigh(gram)
            keep = np.argsort(values)[-nvirt:]
            if len(keep) != nvirt or np.min(values[keep]) < 1e-10:
                raise np.linalg.LinAlgError(
                    f"Could not construct {nvirt} independent virtual orbitals in m={m}"
                )
            V = V @ (vectors[:, keep] / np.sqrt(values[keep])[None, :])

            virtual_psi = [
                _restore_grid(V[:, j], sector.free_indices, len(rho_nodes), len(z_nodes))
                for j in range(nvirt)
            ]
            FV = H @ V
            for j, psi_v in enumerate(virtual_psi):
                hartree_load = _assemble_product_load(
                    psi_v, current.hartree_potential, rho_nodes, z_nodes, quadrature_order
                )
                FV[:, j] += hartree_load[sector.free_indices]
                for occ_rec in occ_records:
                    transition = _solve_transition_potential(
                        occ_rec.psi, psi_v, occ_rec.m, m,
                        rho_nodes, z_nodes, quadrature_order,
                    )
                    exchange_load = _assemble_product_load(
                        occ_rec.psi, transition, rho_nodes, z_nodes, quadrature_order
                    )
                    FV[:, j] -= exchange_load[sector.free_indices]

            Fvv = V.conj().T @ FV
            Fvv = 0.5 * (Fvv + Fvv.conj().T)
            eps_virt, U_virt = np.linalg.eigh(Fvv)
            V_can = V @ U_virt
            FV_can = FV @ U_virt
            Fvv_can = np.diag(eps_virt.astype(np.complex128))
        else:
            eps_virt = np.empty(0)
            V_can = np.empty((H.shape[0], 0), dtype=np.complex128)
            FV_can = np.empty((H.shape[0], 0), dtype=np.complex128)
            Fvv_can = np.empty((0, 0), dtype=np.complex128)

        C_full = np.column_stack((C_occ_can, V_can))
        F_full = np.zeros((n_total, n_total), dtype=np.complex128)
        F_full[:nocc, :nocc] = Focc_can
        F_full[nocc:, nocc:] = Fvv_can
        if nocc and nvirt:
            cross = C_occ_can.conj().T @ FV_can
            F_full[:nocc, nocc:] = cross
            F_full[nocc:, :nocc] = cross.conj().T

        output_coefficients[m] = C_full
        output_energies[m] = np.concatenate((eps_occ, eps_virt))
        output_fock[m] = F_full
        output_fock_occ[m] = Focc_can
        output_orbitals[m] = (
            np.asarray([
                _restore_grid(C_full[:, j], sector.free_indices, len(rho_nodes), len(z_nodes))
                for j in range(n_total)
            ], dtype=np.complex128)
            if n_total else np.empty((0, len(rho_nodes), len(z_nodes)), dtype=np.complex128)
        )

    return output_coefficients, output_orbitals, output_energies, output_fock, output_fock_occ


def run_uhf_fem(
    system,
    rho_nodes,
    z_nodes,
    m_values,
    occupations_alpha=None,
    occupations_beta=None,
    parity_by_m=None,
    n_orbitals_alpha=None,
    n_orbitals_beta=None,
    quadrature_order=8,
    max_iterations=500,
    energy_tolerance=1e-10,
    gradient_tolerance=1e-7,
    initial_step=1.0,
    min_step=1e-7,
    armijo=1e-4,
    eigensolver_tolerance=1e-10,
    eigensolver_maxiter=None,
    eigensolver_ncv=None,
    verbose=False,
):
    """Run UHF optimization in the FEM basis and construct virtual orbitals.

    Parameters
    ----------
    system : ElectronicSystem
        Uses ``Z``, ``B``, ``n_alpha`` and ``n_beta``.
    m_values : sequence[int]
        Magnetic sectors allowed in the calculation.  Occupations are
        conserved separately in each sector during the optimization.
    occupations_alpha, occupations_beta : dict[int, int], optional
        Fixed numbers of occupied orbitals in each m sector. If omitted,
        the occupied states are selected by global one-electron Aufbau.
    parity_by_m : dict[int, {"even", "odd", +1, -1}], optional
        Optional z-reflection symmetry restriction for each m sector.
        Use ``{0: "even"}`` for the 1s^2 2s Be+ configuration. This avoids
        accidentally occupying the nearly degenerate odd 2p_z state.
    n_orbitals_alpha, n_orbitals_beta : int, optional
        Total number of orbitals retained across all supplied m sectors for
        each spin. Defaults to the corresponding electron count. Extra
        orbitals are virtual and are selected by Aufbau after reserving the
        occupied states.
    initial_step : float
        Initial line-search step for the preconditioned Riemannian
        Polak-Ribiere+ orbital optimizer.

    Notes
    -----
    Only occupied orbitals enter the density and nonlinear SCF optimization.
    After convergence, virtual orbitals are constructed by projecting the
    requested one-electron trial space against the occupied space and
    diagonalizing the virtual-virtual Fock block. The full four-index
    Coulomb tensor is never constructed. Each SCF evaluation performs one
    Hartree solve and one Poisson solve per unordered same-spin occupied pair;
    virtual canonicalization requires additional occupied-virtual Poisson
    solves once, after SCF convergence.
    """
    rho_nodes, z_nodes = _validate_mesh(rho_nodes, z_nodes)
    m_values = np.asarray(m_values)
    if m_values.ndim != 1 or len(m_values) == 0:
        raise ValueError("m_values must be a non-empty one-dimensional sequence")
    if not np.issubdtype(m_values.dtype, np.integer):
        raise TypeError("m_values must contain integers")
    m_values = [int(m) for m in m_values]
    if len(set(m_values)) != len(m_values):
        raise ValueError("m_values must be unique")

    parity_map = {}
    if parity_by_m is not None:
        unknown = set(int(k) for k in parity_by_m) - set(m_values)
        if unknown:
            raise ValueError(f"parity_by_m contains unavailable m sectors: {sorted(unknown)}")
        for m in m_values:
            value = parity_by_m.get(m, None)
            if value is None:
                continue
            if isinstance(value, str):
                value_lower = value.lower()
                if value_lower not in ("even", "odd"):
                    raise ValueError("parity values must be 'even', 'odd', +1 or -1")
                parity_map[m] = 1 if value_lower == "even" else -1
            elif value in (1, -1):
                parity_map[m] = int(value)
            else:
                raise ValueError("parity values must be 'even', 'odd', +1 or -1")
        if parity_map and not np.allclose(z_nodes, -z_nodes[::-1], rtol=1e-10, atol=1e-10):
            raise ValueError("z-parity restrictions require a z-symmetric mesh")

    if quadrature_order < 1:
        raise ValueError("quadrature_order must be positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    if initial_step <= 0 or min_step <= 0:
        raise ValueError("Step sizes must be positive")

    n_alpha = int(system.n_alpha)
    n_beta = int(system.n_beta)
    if n_orbitals_alpha is None:
        n_orbitals_alpha = n_alpha
    elif isinstance(n_orbitals_alpha, (bool, np.bool_)) or not isinstance(
        n_orbitals_alpha, (int, np.integer)
    ):
        raise TypeError("n_orbitals_alpha must be an integer")
    if n_orbitals_beta is None:
        n_orbitals_beta = n_beta
    elif isinstance(n_orbitals_beta, (bool, np.bool_)) or not isinstance(
        n_orbitals_beta, (int, np.integer)
    ):
        raise TypeError("n_orbitals_beta must be an integer")
    n_orbitals_alpha = int(n_orbitals_alpha)
    n_orbitals_beta = int(n_orbitals_beta)
    if n_orbitals_alpha < n_alpha or n_orbitals_beta < n_beta:
        raise ValueError("Each spin orbital-space size must be at least its electron count")
    if n_orbitals_alpha < 0 or n_orbitals_beta < 0:
        raise ValueError("Orbital-space sizes cannot be negative")
    occ_a_explicit = _normalise_occupation_map(
        occupations_alpha, m_values, n_alpha, "occupations_alpha"
    )
    occ_b_explicit = _normalise_occupation_map(
        occupations_beta, m_values, n_beta, "occupations_beta"
    )

    sectors = {}
    energies_by_m = {}

    # Build one-electron FEM operators once per magnetic sector.
    for m in m_values:
        T, S, V, free = assemble_fem_matrices(
            rho_nodes, z_nodes, system.Z, system.B, m,
            spin=0.0, quadrature_order=quadrature_order,
        )
        H0 = (T + V).tocsc()
        nfree = H0.shape[0]
        requested_roots = max(
            n_orbitals_alpha, n_orbitals_beta,
            occ_a_explicit[m] if occ_a_explicit is not None else 0,
            occ_b_explicit[m] if occ_b_explicit is not None else 0, 1,
        )
        # Even/odd states interleave in the unrestricted spectrum.  Solve
        # for roughly twice as many roots, then retain the requested parity.
        roots = min(nfree - 1, requested_roots * 2 + 6) if m in parity_map else min(nfree, requested_roots)
        sigma = -0.6 * system.Z**2 - 0.5 * system.B * m
        eps, C0 = _solve_one_electron(
            H0, S, roots, sigma, eigensolver_tolerance,
            eigensolver_maxiter or max(2000, 20 * nfree), eigensolver_ncv,
        )
        if m in parity_map:
            eps, C0 = _filter_z_parity(
                eps, C0, free, len(rho_nodes), len(z_nodes), parity_map[m]
            )
            if len(eps) < requested_roots:
                raise ValueError(
                    f"Only {len(eps)} {('even' if parity_map[m] == 1 else 'odd')} "
                    f"states found in m={m}; need at least {requested_roots}. "
                    "Increase the eigensolver root count or check the mesh."
                )
        H_alpha = (H0 + 0.5 * system.B * S).tocsc()
        H_beta = (H0 - 0.5 * system.B * S).tocsc()
        # A shifted Laplacian is a much better preconditioner than
        # diag(T) for the highly graded atomic FEM mesh.
        preconditioner_shift = max(0.5 * float(system.Z) ** 2, 1.0)
        preconditioner = (T + preconditioner_shift * S).tocsc()
        sectors[m] = _Sector(
            m=m, T=T, S=S, H0=H0, H_alpha=H_alpha, H_beta=H_beta,
            free_indices=free, s_lu=splu(S.tocsc()),
            preconditioner_lu=splu(preconditioner),
            initial_energies=eps, initial_coefficients=C0,
        )
        energies_by_m[m] = eps

    occ_alpha, orbital_counts_alpha = _choose_orbital_space(
        energies_by_m, n_alpha, n_orbitals_alpha, +0.5 * system.B,
        occ_a_explicit, "alpha",
    )
    occ_beta, orbital_counts_beta = _choose_orbital_space(
        energies_by_m, n_beta, n_orbitals_beta, -0.5 * system.B,
        occ_b_explicit, "beta",
    )

    C_alpha = {
        m: sectors[m].initial_coefficients[:, :occ_alpha[m]].copy()
        for m in m_values
    }
    C_beta = {
        m: sectors[m].initial_coefficients[:, :occ_beta[m]].copy()
        for m in m_values
    }

    # The initial one-electron eigenvectors are already S-orthonormal,
    # but normalize explicitly to remove eigensolver roundoff.
    C_alpha = {m: _orthonormalize(C, sectors[m].S) for m, C in C_alpha.items()}
    C_beta = {m: _orthonormalize(C, sectors[m].S) for m, C in C_beta.items()}

    current = _evaluate_state(
        C_alpha, C_beta, sectors, rho_nodes, z_nodes, quadrature_order
    )
    energy_history = [current.energy]
    converged = current.gradient_norm < gradient_tolerance
    accepted_step = float(initial_step)
    iteration = 0
    direction_alpha = current.preconditioned_alpha
    direction_beta = current.preconditioned_beta

    for iteration in range(1, max_iterations + 1):
        grad_norm = current.gradient_norm
        if grad_norm < gradient_tolerance:
            converged = True
            break

        slope = 2.0 * (
            _dict_inner(current.covector_alpha, direction_alpha)
            + _dict_inner(current.covector_beta, direction_beta)
        )
        if not np.isfinite(slope) or slope <= 0.0:
            direction_alpha = current.preconditioned_alpha
            direction_beta = current.preconditioned_beta
            slope = 2.0 * (
                _dict_inner(current.covector_alpha, direction_alpha)
                + _dict_inner(current.covector_beta, direction_beta)
            )

        step = accepted_step
        accepted = False
        candidate_eval = None
        candidate_alpha = None
        candidate_beta = None

        while step >= min_step:
            trial_alpha = _retract(C_alpha, direction_alpha, sectors, step)
            trial_beta = _retract(C_beta, direction_beta, sectors, step)
            trial_eval = _evaluate_state(
                trial_alpha, trial_beta, sectors, rho_nodes, z_nodes,
                quadrature_order,
            )
            armijo_bound = current.energy - armijo * step * slope
            if trial_eval.energy <= armijo_bound:
                accepted = True
                candidate_alpha = trial_alpha
                candidate_beta = trial_beta
                candidate_eval = trial_eval
                break
            step *= 0.5

        if not accepted:
            if verbose:
                print(f"FEM-UHF: line search stalled at iteration {iteration}; |grad|={grad_norm:.3e}")
            break

        energy_change = abs(candidate_eval.energy - current.energy)
        old_evaluation = current
        old_direction = (direction_alpha, direction_beta)
        C_alpha, C_beta = candidate_alpha, candidate_beta
        current = candidate_eval
        direction_alpha, direction_beta = _make_pr_direction(
            current, old_evaluation, old_direction, C_alpha, C_beta, sectors
        )
        energy_history.append(current.energy)
        accepted_step = min(step * 1.5, 2.0 * initial_step)

        if verbose:
            print(
                f"FEM-UHF {iteration:4d}: E={current.energy:.12f} Ha, "
                f"|grad|={current.gradient_norm:.3e}, step={step:.3e}"
            )

        if energy_change < energy_tolerance and current.gradient_norm < gradient_tolerance:
            converged = True
            break

    # Append canonical virtual orbitals. This is a one-time post-SCF step;
    # virtual orbitals do not contribute to the SCF density or energy.
    (C_alpha_full, orbitals_alpha_full, eps_alpha, fock_alpha,
     fock_occ_alpha) = _canonicalize_orbital_space(
        C_alpha, orbital_counts_alpha, "alpha", current, sectors,
        rho_nodes, z_nodes, quadrature_order,
    )
    (C_beta_full, orbitals_beta_full, eps_beta, fock_beta,
     fock_occ_beta) = _canonicalize_orbital_space(
        C_beta, orbital_counts_beta, "beta", current, sectors,
        rho_nodes, z_nodes, quadrature_order,
    )

    return FEMUHFResult(
        energy=current.energy,
        converged=converged,
        iterations=iteration,
        gradient_norm=current.gradient_norm,
        energy_history=np.asarray(energy_history),
        coefficients_alpha=C_alpha_full,
        coefficients_beta=C_beta_full,
        orbital_energies_alpha=eps_alpha,
        orbital_energies_beta=eps_beta,
        fock_occupied_alpha=fock_occ_alpha,
        fock_occupied_beta=fock_occ_beta,
        fock_alpha=fock_alpha,
        fock_beta=fock_beta,
        orbitals_alpha=orbitals_alpha_full,
        orbitals_beta=orbitals_beta_full,
        density_alpha=current.density_alpha,
        density_beta=current.density_beta,
        occupations_alpha=occ_alpha,
        occupations_beta=occ_beta,
        orbital_counts_alpha=orbital_counts_alpha,
        orbital_counts_beta=orbital_counts_beta,
    )
